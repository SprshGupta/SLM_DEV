---
name: aws-finetune-serve
description: >-
  Turn a client's domain-specific FAQ/information into a fine-tuned LLM served
  as an HTTPS endpoint, using only AWS managed services. Use when someone
  provides raw domain data (FAQ, Q&A, CSV, docs, JSON) and wants it converted to
  training JSONL, fine-tuned on AWS, and deployed as a callable inference
  endpoint. Covers the S3 -> convert -> fine-tune -> deploy -> API Gateway
  pipeline, choosing between Amazon SageMaker and Amazon Bedrock, IAM
  prerequisites, the data schema, and cost/region guardrails.
---

# AWS fine-tune & serve (managed services only)

Goal: **client raw data -> our JSONL -> fine-tuned model -> HTTPS endpoint**, with
zero servers to manage. Every component is an AWS managed service.

## When to use this skill

Use it whenever the task is "a client gave us domain data, make a custom model
they can call." Follow the workflow below in order. Load the reference files only
when you reach the step that needs them (they hold the exact commands).

## The two decisions, up front

Before building anything, settle these with the user — they determine the whole
path. See `references/architecture.md` for the full decision matrix and cost math.

1. **Which managed fine-tune/serve platform?**
   - **Amazon Bedrock** — fully serverless; you never touch an instance. Best when
     the base model is Bedrock-supported in the region and the client can accept
     Provisioned Throughput pricing for serving. Path: `references/bedrock-path.md`.
   - **Amazon SageMaker** (JumpStart) — supports Llama 3.2 directly (matches this
     repo), gives full control, and can serve via **Serverless Inference**
     (scale-to-zero, CPU) for small/intermittent load or a real-time instance
     endpoint for steady load. Path: `references/sagemaker-path.md`.
   - Default recommendation: **SageMaker + Serverless Inference** for a Llama 3.2
     1B style model, because it scales to zero (cheap when idle) and matches the
     model already in this repo. Switch to Bedrock when the client wants zero
     infra and the base model is available.

2. **Region.** Fine-tunable base models differ by region. The configured region
   here is `ap-south-1`. **Verify availability live before committing** (see next
   section) — do not assume a model is fine-tunable in a given region.

## Step 0 — Verify the account & options (read-only)

Credentials/permissions and model availability must be checked against the live
account. Run only read/describe/list calls — never start a job here:

```bash
aws sts get-caller-identity                     # who am I, which account
aws configure get region                        # confirm region
# Bedrock: which base models can be fine-tuned in this region?
aws bedrock list-foundation-models \
  --query "modelSummaries[?contains(customizationsSupported, 'FINE_TUNING')].[modelId,providerName]" \
  --output table
# SageMaker JumpStart model availability is checked via the SDK (see sagemaker-path.md)
```

If these fail with `InvalidClientTokenId`/`AccessDenied`, stop and tell the user
their CLI credentials need refreshing or the role lacks permissions — do not
guess around it.

## Step 1 — Ingest client data to S3

Client data lands in a raw S3 prefix. Accept whatever they send (CSV, JSON,
JSONL, text, exported FAQ). One bucket, three prefixes:

```
s3://<bucket>/clients/<client-id>/raw/        # exactly what they gave us
s3://<bucket>/clients/<client-id>/processed/  # our converted JSONL
s3://<bucket>/clients/<client-id>/model/      # training output / artifacts
```

## Step 2 — Convert to our training JSONL

Use `scripts/convert_to_jsonl.py` (stdlib only; runs locally or inside Lambda).
It auto-detects the input shape and writes the right dialect for the chosen
platform. See `references/data-format.md` for the accepted inputs and schemas.

```bash
# For the SageMaker path (Alpaca-style instruction/input/output):
python scripts/convert_to_jsonl.py --input raw/faq.csv --out-dir processed/ \
  --format sagemaker --val-split 0.1
# For the Bedrock path (prompt/completion):
python scripts/convert_to_jsonl.py --input raw/faq.csv --out-dir processed/ \
  --format bedrock --val-split 0.1
```

Always review a few output rows with the user before training — garbage in,
garbage out. Then upload `processed/*.jsonl` to the processed S3 prefix.

## Step 3 — Fine-tune (managed job)

Pick the matching reference and follow it exactly:
- SageMaker: `references/sagemaker-path.md` (JumpStart estimator or `create-training-job`).
- Bedrock: `references/bedrock-path.md` (`create-model-customization-job --customization-type FINE_TUNING`).

Both are asynchronous. Poll `describe-training-job` / `get-model-customization-job`
until `Completed`/`Failed`. Never block on a job in a tight loop — check
periodically.

## Step 4 — Deploy an endpoint

- SageMaker: `create-model` -> `create-endpoint-config` (ServerlessConfig or an
  instance ProductionVariant) -> `create-endpoint`. Invoke with
  `sagemaker-runtime invoke-endpoint`.
- Bedrock: `create-provisioned-model-throughput` for the custom model, then invoke
  with `bedrock-runtime invoke-model` / `converse`.

## Step 5 — Expose a clean HTTPS endpoint

Front the model with **API Gateway (HTTP API) -> Lambda proxy** so the client gets
one authenticated HTTPS URL that hides the SageMaker/Bedrock specifics, applies
the same prompt template used in training, and returns clean JSON. Template and
Lambda handler guidance live in `references/architecture.md`.

## Step 6 — Orchestrate (optional but recommended)

For a repeatable, hands-off pipeline, wire Steps 1-4 with **EventBridge ->
Step Functions**: an upload to `raw/` triggers a state machine that converts,
trains (`.sync` integration), and deploys, then notifies via SNS. A starter state
machine is in `assets/stepfunctions/pipeline.asl.json`. IAM role templates are in
`assets/iam/`.

## Guardrails

- **Read-only exploration.** While designing, use only `describe`/`list`/`get`/
  `help`. Creating training jobs, endpoints, or provisioned throughput **spends
  money and must be explicitly confirmed by the user** first — state the expected
  cost (see architecture.md) before creating anything.
- **Cost traps:** SageMaker real-time endpoints and Bedrock Provisioned
  Throughput bill *per hour while they exist*, even idle. Prefer Serverless
  Inference, and always tell the user how to tear down (`delete-endpoint`,
  `delete-provisioned-model-throughput`) when done.
- **Per-client isolation:** one S3 prefix, one model name, one endpoint per
  client. Namespace everything with `<client-id>`.
- **PII:** client FAQ data may contain personal data. Keep buckets private +
  encrypted (SSE-S3/KMS), and confirm data-handling expectations with the user.
```
