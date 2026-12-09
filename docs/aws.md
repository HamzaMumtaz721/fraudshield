# AWS Deployment (FraudShield)

Region: `ap-southeast-2` (Sydney). Account: `371397857831`.

## Architecture

| Component | AWS resource | Name |
|---|---|---|
| Container registry | ECR repository | `fraudshield-api` |
| Compute | ECS cluster (Fargate) | `fraudshield` |
| Service | ECS service, 1 task, public IP | `fraudshield-api` |
| Task definition | ECS task definition family | `fraudshield-api` |
| Task permissions | IAM execution role | `fraudshieldEcsExecutionRole` |
| Secret | SSM SecureString parameter | `/fraudshield/api-key` |
| Logs | CloudWatch log group | `/ecs/fraudshield-api` |
| Alarms | CloudWatch alarms | `fraudshield-high-cpu` and other `fraudshield-*` alarms |
| Alerts | SNS topic (email) | `fraudshield-alerts` |
| Model artifacts | S3 bucket | `fraudshield-371397857831-artifacts` |
| Firewall | Security group (port 8000) | `sg-045734325a72ef49a` |
| CI/CD identity | IAM role assumed via GitHub OIDC | `fraudshield-github-deploy` |
| Operator identity | IAM user (CLI) | `fraudshield-deployer` |

## Deployment flow

1. A pull request runs CI: ruff lint, pytest, bandit + pip-audit, Docker build and smoke test.
2. On merge to `main`, the `deploy` job assumes `fraudshield-github-deploy` through OIDC.
   No long-lived AWS keys are stored in GitHub.
3. The job builds the image, tags it with the commit SHA, and pushes it to ECR.
4. It renders `aws/task-definition.json` with the new image, registers a new revision,
   and updates the `fraudshield-api` service.
5. ECS starts the new task, waits for it to become healthy, then stops the old one.
6. At startup the container reads the API key from SSM. The key is injected by ECS as a
   secret, never written into the image, the repo or the task definition in plain text.

## Rollback

Each deployment is a numbered task-definition revision, so rolling back means pointing
the service at the previous revision:

```powershell
aws ecs list-task-definitions --family-prefix fraudshield-api --sort DESC --region ap-southeast-2
aws ecs update-service --cluster fraudshield --service fraudshield-api `
  --task-definition fraudshield-api:<previous-revision> --region ap-southeast-2
```

Model rollback is separate and is handled in the MLflow registry by moving the
`champion` alias back to the previous version (`src/models/promote.py`).

## Access control

- The API requires an `X-API-Key` header. The key lives only in SSM Parameter Store
  (SecureString) and is compared in constant time. Requests without it get `401`.
- The container runs as a non-root user.
- The security group allows port 8000 only from the team's current IP (`/32`), not
  `0.0.0.0/0`. Old IPs are revoked when they change.
- GitHub Actions uses short-lived OIDC credentials. The deploy role can only be assumed
  by workflows on this repository's `main` branch.
- `iam:PassRole` is limited to `fraudshieldEcsExecutionRole`, and only to ECS tasks.
- IAM: the operator user started with AdministratorAccess for setup; it was replaced by a
  scoped policy limited to the FraudShield resources (`aws/deployer-policy.json`).
  Verified: ECS, SSM, logs and S3 commands still work, while `iam:CreateUser` and
  `ec2:DescribeInstances` are denied. The console sign-in (AWS Builder ID via Google)
  is protected with an authenticator-app MFA device.

## Using the live API

```powershell
$REGION = "ap-southeast-2"
$IP  = .\scripts\get-api-ip.ps1
$KEY = aws ssm get-parameter --name /fraudshield/api-key --with-decryption `
         --query Parameter.Value --output text --region $REGION
Invoke-RestMethod "http://${IP}:8000/health"
Invoke-RestMethod "http://${IP}:8000/predict" -Method Post `
  -Headers @{ "X-API-Key" = $KEY } -ContentType "application/json" `
  -Body '{"step":1,"type":"TRANSFER","amount":181.0,"oldbalanceOrg":181.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
```

The public IP changes every time a task restarts, so always look it up with the script.

## Cost control

- One Fargate task (0.25 vCPU / 0.5 GB) runs only during testing and demos.
- When not in use, the service is scaled to zero:
  `aws ecs update-service --cluster fraudshield --service fraudshield-api --desired-count 0 --region ap-southeast-2`
- An AWS Budget with email alerts watches monthly spend.
- CloudWatch log retention is limited, and old ECR images can be deleted.

## Reproducing the setup

1. Create the ECR repository, log group, SSM parameter, S3 bucket and security group.
2. Create `fraudshieldEcsExecutionRole` with `AmazonECSTaskExecutionRolePolicy` plus
   `aws/ecs-ssm-policy.json` (read access to `/fraudshield/api-key`).
3. Create the ECS cluster `fraudshield` and register `aws/task-definition.json`.
4. Create the service `fraudshield-api` (Fargate, public subnet, public IP on,
   the security group above).
5. Create the GitHub OIDC provider and the `fraudshield-github-deploy` role, and put
   its ARN in `.github/workflows/ci.yml`.
6. Create the alarms and the `fraudshield-alerts` topic, and confirm the email
   subscription.
7. Attach `aws/deployer-policy.json` to the operator user and remove AdministratorAccess.

## Cleanup (after evaluation)

Run as `fraudshield-deployer` (allowed by the scoped policy):

```powershell
$REGION = "ap-southeast-2"
aws ecs update-service --cluster fraudshield --service fraudshield-api --desired-count 0 --region $REGION
aws ecs delete-service --cluster fraudshield --service fraudshield-api --force --region $REGION
aws ecs delete-cluster --cluster fraudshield --region $REGION
aws ecs list-task-definitions --family-prefix fraudshield-api --region $REGION --query "taskDefinitionArns[]" --output text |
  ForEach-Object { $_ -split "\s+" } | Where-Object { $_ } |
  ForEach-Object { aws ecs deregister-task-definition --task-definition $_ --region $REGION | Out-Null }
aws ecr delete-repository --repository-name fraudshield-api --force --region $REGION
aws logs delete-log-group --log-group-name /ecs/fraudshield-api --region $REGION
aws ssm delete-parameter --name /fraudshield/api-key --region $REGION
aws cloudwatch describe-alarms --alarm-name-prefix fraudshield --query "MetricAlarms[].AlarmName" --output text --region $REGION
aws cloudwatch delete-alarms --alarm-names <names-from-above> --region $REGION
aws sns delete-topic --topic-arn arn:aws:sns:ap-southeast-2:371397857831:fraudshield-alerts --region $REGION
aws s3 rm s3://fraudshield-371397857831-artifacts --recursive
aws s3api delete-bucket --bucket fraudshield-371397857831-artifacts --region $REGION
aws ec2 delete-security-group --group-id sg-045734325a72ef49a --region $REGION
```

Then, signed in to the console (Admin), delete the IAM roles `fraudshieldEcsExecutionRole`
and `fraudshield-github-deploy`, the GitHub OIDC provider, the user `fraudshield-deployer`
(and its access key), the policy `fraudshield-deployer-least-privilege`, and the budget.
