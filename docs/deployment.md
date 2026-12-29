# CI/CD and AWS notes

## What runs when

| Event | What happens |
|---|---|
| Pull request | Lint, unit tests, checks on the real dataset, the model quality gate, a Terraform plan against a fake AWS, and a Docker build that is started and called |
| Merge to `main` | The same checks, then build and push the image, `terraform apply`, wait for the new container, call the live API |
| By hand | Roll back, pause, or tear down (below) |

Until AWS is set up, the deploy job is skipped and everything else still runs.

## Quality gate

`python -m training.quality_gate` scores on the 2015 holdout and fails the build if any of these is false:

1. The committed champion reproduces the PR-AUC on its card, and was trained on the pinned dataset.
2. Its PR-AUC is at least 1.55 times guessing, and its cost at most 0.90 of the best no-model policy.
3. It has not lost more than 0.002 PR-AUC against the champion on `main`.
4. **Retraining with the code in the pull request** gives a model within 0.002 of the champion.
   Without this, a change that breaks a feature would pass, because the committed model file is still the old one.

The limits are in `training/config.yaml`, so loosening one shows up in the diff.
The gate retrains only the champion's model type, not all five, which keeps it under a minute.

## What is in git

- **The champion is**, at 1.4 MB. Merging a change to `models/champion/` is what deploys a model, so each one is
  reviewed next to its model card, and CI needs no AWS access. Git keeps every version, so if models grew past about
  50 MB, or changed daily, they should move to S3.
- **The dataset is not.** CI downloads it from Zenodo, checks the md5 in `data/manifest.yaml`, and caches it.

## Architecture

The whole system is drawn in [architecture.md](architecture.md). This is the AWS part.

```
Internet ─ HTTPS ─> API Gateway ─ VPC link ─> ECS Fargate container ─> S3 (prediction logs, 90 days)
                    10 requests/s             checks the API key       CloudWatch (container logs, 14 days)
                                              image from ECR, key from Parameter Store
```

- **ECS Fargate, not App Runner.** AWS [no longer accepts new App Runner customers](https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html).
- **API Gateway, not a load balancer.** It gives HTTPS without a domain name, and rate limiting, for $1 per million requests.
  A load balancer costs about $24 a month more here. The catch is that nothing retries a request sent to a container that is just
  stopping, so a deployment can cause a few errors. With several containers and steady traffic, a load balancer is the better choice.
- **Public subnets, no NAT gateway.** A NAT gateway would cost about $33 a month. The security group lets only API Gateway connect.
- **One container.** If it crashes, the API is down until ECS replaces it.

## Security

- **No AWS keys anywhere.** GitHub Actions gets credentials that last an hour, and only for this repository's `main` branch.
- The deploy role cannot create or change IAM roles. The three roles come from `infra/bootstrap.yaml`, which a person applies.
- **Scoring needs an `X-API-Key` header.** Terraform generates the key, and it is kept out of Terraform's state.
  `/health`, `/model-info` and `/docs` are open. `/metrics` is not reachable from the internet.
- The rate limit covers the whole API, not each caller, so one caller can use it up. It is set to what the container
  can handle ([load test](monitoring.md#load-test)). Locally there is no limit.

## Prediction logs

The API writes to its own disk, and a background thread copies new lines to S3 every minute and at shutdown.
Requests never wait for S3, and a failed upload is retried. A container that is killed outright loses up to a minute.
`read_log("s3://loan-default-predictions-<account id>")` reads the logs of every container.

## Monthly cost

US East (N. Virginia) list prices from the AWS price list, December 2026, for 730 hours and light demo traffic:

| Item | USD |
|---|---|
| Fargate, 0.25 vCPU and 0.5 GB | 9.01 |
| Public IPv4 address | 3.65 |
| Private DNS zone and service registry | 0.60 |
| Images, logs, API requests | under 1.00 |
| **Total** | **about 14** |

To cut it:

- **Pause when nobody is looking:** 0 containers costs about $1 a month.
- **ARM containers** cost 20% less. The image would need an ARM build.
- **Fargate Spot** (`use_spot`) is much cheaper, but AWS can stop the only container at any time.
- **Lambda** would cost close to nothing at demo traffic, with a wait of some seconds on the first request.

## Set up AWS once

You need an AWS account. No AWS key leaves it, and nothing needs installing.

1. Sign in to the [AWS console](https://console.aws.amazon.com/), choose the **us-east-1** region, and open **CloudShell** (the terminal icon in the top bar).
2. Paste this, with your email address if you want an alert when spending nears $20 a month:

   ```bash
   curl -sSfO https://raw.githubusercontent.com/Ohiani1/loan-default-project/main/infra/bootstrap.yaml
   aws cloudformation deploy --stack-name loan-default-bootstrap --template-file bootstrap.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameter-overrides BudgetEmail=you@example.com
   aws cloudformation describe-stacks --stack-name loan-default-bootstrap \
     --query "Stacks[0].Outputs[0].OutputValue" --output text
   ```

   If it says that the GitHub identity provider already exists, add `CreateGitHubProvider=no` and run it again.
3. Copy the line it prints, which starts with `arn:aws:iam`. In the GitHub repository, go to
   **Settings > Secrets and variables > Actions > Variables**, and save it as `AWS_ROLE_ARN`.
4. In **Actions > Deploy**, choose **Run workflow**. This is the step that starts the monthly cost.

For another region, also save it as the variable `AWS_REGION`, and run step 2 there.

## Operate it

```bash
# The API key (CloudShell)
aws ssm get-parameter --name /loan-default/api-key --with-decryption --query Parameter.Value --output text

gh workflow run deploy.yml -f image_tag=<commit>   # roll back to an earlier image, without a rebuild
gh workflow run deploy.yml -f containers=0         # pause; run it with 1 to resume
gh workflow run teardown.yml -f confirm=delete     # delete everything, prediction logs included
```

The same buttons are on the repository's Actions tab. The next merge to `main` undoes a rollback or a pause, so revert the bad change too.
