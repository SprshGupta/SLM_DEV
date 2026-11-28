# SageMaker path (fine-tune + serve)

Managed training job + managed endpoint. Two ways to drive it: the **JumpStart
SDK** (simplest for Llama) or raw **`aws sagemaker` CLI**. Prefer the SDK.

> All commands below create billable resources. Confirm with the user and verify
> the base model is available in the region first. Design/exploration stays
> read-only (`describe-*`, `list-*`, and the SDK's `list_jumpstart_models`).

## Prerequisites

- An S3 bucket with `processed/train.jsonl` (+ `validation.jsonl`) and a
  `template.json` (see `data-format.md`).
- A SageMaker **execution role** (see `assets/iam/`) with S3 + SageMaker access.
- `pip install sagemaker` where you run the SDK.

## A. Fine-tune with the JumpStart SDK (recommended)

```python
from sagemaker.jumpstart.estimator import JumpStartEstimator

# Confirm the model id/version is available in your region before running:
#   from sagemaker.jumpstart.notebook_utils import list_jumpstart_models
#   list_jumpstart_models(filter="task == textgeneration")
MODEL_ID = "meta-textgeneration-llama-3-2-1b"  # verify exact id live

estimator = JumpStartEstimator(
    model_id=MODEL_ID,
    environment={"accept_eula": "true"},   # Llama requires EULA acceptance
    instance_type="ml.g5.2xlarge",         # smallest GPU that fits; verify quota
    role="<SAGEMAKER_EXECUTION_ROLE_ARN>",
)
estimator.set_hyperparameters(
    instruction_tuned="True",
    epoch="3",
    per_device_train_batch_size="4",
    # PEFT/LoRA is the JumpStart default for Llama -> cheaper, faster.
)
estimator.fit({"training": "s3://<bucket>/clients/<id>/processed/"})
```

## B. Fine-tune with raw CLI (if not using the SDK)

```bash
aws sagemaker create-training-job \
  --training-job-name ft-<client-id>-<date> \
  --role-arn <SAGEMAKER_EXECUTION_ROLE_ARN> \
  --algorithm-specification TrainingImage=<jumpstart-or-hf-training-image>,TrainingInputMode=File \
  --input-data-config '[{"ChannelName":"training","DataSource":{"S3DataSource":{"S3DataType":"S3Prefix","S3Uri":"s3://<bucket>/clients/<id>/processed/","S3DataDistributionType":"FullyReplicated"}}}]' \
  --output-data-config S3OutputPath=s3://<bucket>/clients/<id>/model/ \
  --resource-config InstanceType=ml.g5.2xlarge,InstanceCount=1,VolumeSizeInGB=50 \
  --stopping-condition MaxRuntimeInSeconds=86400 \
  --hyper-parameters instruction_tuned=True,epoch=3

# poll:
aws sagemaker describe-training-job --training-job-name ft-<client-id>-<date> \
  --query "TrainingJobStatus"
```

## C. Deploy

### Simplest: SDK deploy

```python
predictor = estimator.deploy(
    # Serverless (scale-to-zero) - best for small/bursty load:
    # serverless_inference_config=sagemaker.serverless.ServerlessInferenceConfig(
    #     memory_size_in_mb=6144, max_concurrency=5),
    instance_type="ml.g5.xlarge",   # OR use serverless config above
    endpoint_name="ep-<client-id>",
)
print(predictor.predict({"inputs": "What are your support hours?"}))
```

### CLI equivalent

```bash
aws sagemaker create-model \
  --model-name m-<client-id> --execution-role-arn <ROLE_ARN> \
  --primary-container Image=<inference-image>,ModelDataUrl=s3://<bucket>/clients/<id>/model/model.tar.gz

# Serverless Inference (no idle cost):
aws sagemaker create-endpoint-config \
  --endpoint-config-name ec-<client-id> \
  --production-variants '[{"VariantName":"v1","ModelName":"m-<client-id>","ServerlessConfig":{"MemorySizeInMB":6144,"MaxConcurrency":5}}]'

# OR real-time instance endpoint (steady load):
# --production-variants '[{"VariantName":"v1","ModelName":"m-<client-id>","InstanceType":"ml.g5.xlarge","InitialInstanceCount":1}]'

aws sagemaker create-endpoint \
  --endpoint-name ep-<client-id> --endpoint-config-name ec-<client-id>

aws sagemaker describe-endpoint --endpoint-name ep-<client-id> --query "EndpointStatus"
```

## D. Invoke

```bash
aws sagemaker-runtime invoke-endpoint \
  --endpoint-name ep-<client-id> \
  --content-type application/json \
  --body '{"inputs":"What are your support hours?","parameters":{"max_new_tokens":128,"do_sample":false}}' \
  /dev/stdout
```

Wrap this call in the Step 5 Lambda so the client gets a clean HTTPS API.

## Notes

- Exact JumpStart `model_id`, supported `instance_type`s, and hyperparameter names
  change over time and by region — list them live rather than trusting these
  verbatim.
- GPU instances (`ml.g5.*`) usually need a **service quota increase** on a new
  account; check `Service Quotas` first. Serverless Inference avoids instance
  quotas but is CPU-only.
- Tear down endpoints when idle (see `architecture.md` teardown checklist).
```
