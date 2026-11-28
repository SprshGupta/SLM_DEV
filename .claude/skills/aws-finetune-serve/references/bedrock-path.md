# Bedrock path (fine-tune + serve)

Fully serverless: no instances at any stage. Works only for base models that
support `FINE_TUNING` **in the chosen region** — verify first.

> These commands create billable resources. Confirm with the user first.
> Provisioned Throughput in particular bills per hour once created.

## Step 1 — Verify a fine-tunable base model exists (read-only)

```bash
aws bedrock list-foundation-models \
  --query "modelSummaries[?contains(customizationsSupported, 'FINE_TUNING')].[modelId,providerName]" \
  --output table
```

If the list is empty in this region (`ap-south-1`), either switch region or use the
SageMaker path. Do not assume a model is fine-tunable.

## Step 2 — Upload training data

`processed/train.jsonl` in `{prompt, completion}` form (converter `--format bedrock`),
in an S3 bucket the Bedrock role can read. Respect per-model record-count and
token limits.

## Step 3 — Create the fine-tuning job

```bash
aws bedrock create-model-customization-job \
  --job-name ft-<client-id>-<date> \
  --custom-model-name cm-<client-id> \
  --role-arn <BEDROCK_CUSTOMIZATION_ROLE_ARN> \
  --base-model-identifier <fine-tunable-model-id-from-step-1> \
  --customization-type FINE_TUNING \
  --training-data-config '{"s3Uri":"s3://<bucket>/clients/<id>/processed/train.jsonl"}' \
  --output-data-config '{"s3Uri":"s3://<bucket>/clients/<id>/model/"}' \
  --hyper-parameters epochCount=3,batchSize=1,learningRate=0.0001

# poll:
aws bedrock get-model-customization-job --job-identifier ft-<client-id>-<date> \
  --query "status"
```

When complete, the custom model appears in `aws bedrock list-custom-models`.

## Step 4 — Make it callable (Provisioned Throughput)

A custom model must have Provisioned Throughput to be invoked.

```bash
aws bedrock create-provisioned-model-throughput \
  --provisioned-model-name pt-<client-id> \
  --model-id <custom-model-arn-from-list-custom-models> \
  --model-units 1
```

Bills per model-unit-hour until deleted — tell the user, and delete when idle:
`aws bedrock delete-provisioned-model-throughput --provisioned-model-id <id>`.

## Step 5 — Invoke

```bash
aws bedrock-runtime invoke-model \
  --model-id <provisioned-model-arn> \
  --content-type application/json \
  --body '{"prompt":"What are your support hours?","max_gen_len":128,"temperature":0}' \
  /dev/stdout
```

(The exact request body schema depends on the base model family — match it to the
provider's format.) Wrap this in the Step 5 Lambda for a clean client HTTPS API.

## Notes

- Fine-tunable model availability and the request/response body schema are
  provider- and region-specific; confirm live.
- No instances, no quotas to raise for training, but Provisioned Throughput has its
  own limits/commitments — check before promising latency/throughput.
```
