# IAM templates

Replace `<BUCKET>` with the client data bucket before use. These are starting
points — tighten scopes per client/environment.

| File | Attach as | Used by |
| ---- | --------- | ------- |
| `sagemaker-trust-policy.json` | Trust policy | SageMaker execution role |
| `sagemaker-execution-policy.json` | Permission policy | SageMaker execution role (training jobs + endpoints): S3 data, CloudWatch logs, ECR image pulls |
| `bedrock-customization-trust-policy.json` | Trust policy | Bedrock customization role |
| `bedrock-customization-policy.json` | Permission policy | Bedrock customization role: read training data, write output artifacts |

The policy JSONs are valid IAM policy documents (no comment keys) so they can be
passed directly to `aws iam create-policy --policy-document file://...`.

Additional roles you will also need (standard managed policies usually suffice —
create per least privilege):

- **Lambda execution roles** (convert + deploy + serving proxy): CloudWatch Logs,
  the relevant S3 access, and `sagemaker:InvokeEndpoint` or
  `bedrock:InvokeModel` for the serving proxy.
- **Step Functions role**: `lambda:InvokeFunction`, `sagemaker:CreateTrainingJob`
  + `sagemaker:DescribeTrainingJob` (for `.sync`), `sns:Publish`, and `iam:PassRole`
  for the SageMaker execution role.
