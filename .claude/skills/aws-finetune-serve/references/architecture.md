# Architecture & decisions

All components are AWS **managed** services — nothing to patch, SSH into, or scale
by hand.

## End-to-end flow

```
            client data (FAQ / CSV / docs / JSON)
                           |
                 upload to S3  (raw/ prefix)
                           |
        EventBridge rule on "Object Created"  (optional automation)
                           |
            +--------------- Step Functions ----------------+
            | 1. Lambda: convert_to_jsonl -> processed/     |
            | 2. SageMaker CreateTrainingJob  (.sync)       |   <-- or Bedrock
            |    OR Bedrock CreateModelCustomizationJob     |       customization
            | 3. Deploy: Endpoint / Provisioned Throughput  |
            | 4. SNS notify "ready"                         |
            +-----------------------------------------------+
                           |
   client  --->  API Gateway (HTTP API)  --->  Lambda proxy  --->  model
                                                                 (SageMaker
                   returns JSON { "answer": ... }               endpoint or
                                                                 Bedrock runtime)
```

## Service roles

| Concern              | Managed service                                   |
| -------------------- | ------------------------------------------------- |
| Storage              | Amazon S3 (raw / processed / model artifacts)     |
| Data conversion      | AWS Lambda (runs `scripts/convert_to_jsonl.py`)   |
| Fine-tuning          | SageMaker Training Job **or** Bedrock customization |
| Model hosting        | SageMaker Endpoint (Serverless or real-time) **or** Bedrock Provisioned Throughput |
| Public API           | API Gateway (HTTP API) + Lambda proxy             |
| Orchestration        | AWS Step Functions + EventBridge                  |
| Notifications        | Amazon SNS                                         |
| Identity / access    | IAM roles (see `assets/iam/`)                      |
| Logs / metrics       | Amazon CloudWatch                                  |

## Decision matrix: SageMaker vs Bedrock

| Factor                | SageMaker (JumpStart)                      | Bedrock                                   |
| --------------------- | ----------------------------------------- | ----------------------------------------- |
| Base model control    | Full (incl. Llama 3.2, matches this repo) | Only Bedrock-supported, fine-tunable ones |
| Infra to manage       | None with Serverless Inference            | None at all                               |
| Serve when idle       | **Serverless = scale to zero (cheap)**    | Provisioned Throughput bills per hour     |
| Steady high load      | Real-time instance endpoint               | Provisioned Throughput                    |
| Fine-tune input       | JSONL instruction/output (+ template.json)| JSONL `{prompt, completion}`              |
| Invoke                | `sagemaker-runtime invoke-endpoint`       | `bedrock-runtime invoke-model`/`converse` |
| Best for this project | **Yes** (Llama 3.2 1B, intermittent load) | When client wants zero infra & model exists |

**Default:** SageMaker JumpStart fine-tune + **Serverless Inference** endpoint for a
Llama 3.2 1B-scale model with bursty traffic. Choose Bedrock when the base model is
available in-region and the client prefers no infrastructure and steady throughput.

## Cost traps (state these to the user before creating anything)

- **SageMaker real-time endpoint**: billed per instance-hour for as long as the
  endpoint exists, even with zero requests. Tear down with `delete-endpoint`.
- **SageMaker Serverless Inference**: billed per request + duration; **no idle
  cost**. CPU only, memory up to a few GB — fine for a 1B model, not a 70B one.
- **Bedrock Provisioned Throughput**: billed per model-unit-hour with an hourly
  commitment, whether or not it is called. Delete with
  `delete-provisioned-model-throughput`.
- **Training jobs**: billed for the instance only while the job runs; they stop
  themselves. Pick the smallest instance that fits the model.
- **S3 / Lambda / Step Functions / API Gateway**: negligible for this use case.

## Serving Lambda proxy (Step 5)

The proxy Lambda does three things so the client sees a clean contract:
1. Apply the **same prompt template used in training** (see this repo's
   `config.py` `PROMPT_TEMPLATE`) — training/serving format must match.
2. Call the model (`sagemaker-runtime invoke-endpoint` or `bedrock-runtime`).
3. Return `{"answer": "..."}` and map errors to proper HTTP codes.

Keep the template in one shared place (Lambda env var or layer) so it cannot drift
from training.

## Teardown checklist (give to the user when the engagement ends)

```bash
aws sagemaker delete-endpoint --endpoint-name <name>
aws sagemaker delete-endpoint-config --endpoint-config-name <name>
aws sagemaker delete-model --model-name <name>
# Bedrock:
aws bedrock delete-provisioned-model-throughput --provisioned-model-id <id>
# S3 artifacts, Lambda, Step Functions, API Gateway as applicable.
```
