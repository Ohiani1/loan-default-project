# Architecture and design decisions

![Architecture](architecture.svg)

1. **Train.** `training/` downloads the pinned dataset, compares four models and a baseline, and logs every run to MLflow.
   The winner becomes champion only if it beats the current one on the 2015 holdout. It is then exported to `models/champion/`.
2. **Ship.** The champion is a file in git, so a new model goes through a pull request like any other change.
   CI scores it, retrains it, and refuses a worse one. Merging builds one image with the code and the model, and Terraform deploys it.
3. **Serve.** API Gateway forwards requests to one container, which validates, scores and logs them.
4. **Watch.** A daily job compares the last 7 days of logs with the champion's training loans, and opens a GitHub issue when they differ.

## Decisions

| Decision | Instead of | Why | What it costs |
|---|---|---|---|
| Split by date | Random split | A random split lets the model learn from loans issued after the ones it is tested on | [Details](training.md#split-by-date) |
| PR-AUC to rank models, assumed costs to set the threshold | Accuracy, recall, class weights | [Why PR-AUC](training.md#why-pr-auc) | The 3 to 1 cost ratio is an assumption |
| MLflow, run locally | Weights & Biases, or files in S3 | Runs, versions and the champion alias in one open-source tool, with no account | The run history is on the machine that trained. Only the champion is shared, through git |
| The champion in git, inside the image | Loading it from a registry at startup | One tag fixes code and model, so a rollback restores both, and the API needs no MLflow server | A new model needs a new image |
| ECS Fargate | Kubernetes (EKS) | One service with one container. An EKS control plane costs $73 a month before any container runs | Moving to Kubernetes later means rewriting the service definition |
| API Gateway | Load balancer | HTTPS without a domain, and rate limiting, for about $24 a month less | [No retry when a container stops](deployment.md#architecture) |
| PSI on training deciles | KS test, Evidently's PSI | [KS flags everything, Evidently's bins flag nothing](monitoring.md#drift) | Limits have to be checked against the data |
| A GitHub issue as the alert | Slack, email | No extra account or secret, and it closes itself | Public, so it holds totals only |
| Retraining by hand | On drift, on a schedule | [Drift brings no new loan outcomes](monitoring.md#retraining) | A person has to act |
| GitHub Actions for scheduling | Airflow, Prefect | One daily job with no dependencies between tasks | Late or skipped runs are possible |

## At 100 times the traffic

The API now accepts at most 10 requests a second. These are estimates for 1,000 a second, from the
[load test](monitoring.md#load-test) and AWS list prices. None of it has been built.

- **More containers first.** One vCPU handled 75 requests a second with a p95 of 118 ms, so this needs about 14 vCPUs, or roughly
  $450 a month, plus room for a container to fail. The API keeps no state, so it only needs autoscaling.
- **Then cheaper scoring.** About 8 of the 9 ms per loan go to scikit-learn's preprocessing on a one-row table.
  Replacing that step for single loans would save more than a bigger machine.
- **A load balancer instead of API Gateway.** 1,000 requests a second is 2.6 billion a month. API Gateway charges about $1 per
  million, so it would cost over $2,000 a month, more than the containers. A load balancer also retries around a stopping container.
- **Prediction logs in Parquet, queried with Athena.** The drift job now reads 7 days of JSON into memory. That would be about
  600 million rows. PSI needs only a sample or the counts per bin.
- **A shared MLflow server**, once more than one person trains models.
- **Kubernetes only for a reason other than traffic**, such as many services or a team that already runs it. Fargate scales to this size.
