# Loan default platform

[![Deploy](https://github.com/Ohiani1/loan-default-project/actions/workflows/deploy.yml/badge.svg)](https://github.com/Ohiani1/loan-default-project/actions/workflows/deploy.yml)

A model that predicts loan default, and the system that keeps it honest in production: a quality gate that refuses a worse model,
deployment to AWS on every merge, and a daily check that opens a GitHub issue when live loans stop looking like the training data.

**Live API:** [interactive docs](https://hj27xl9ye7.execute-api.us-east-1.amazonaws.com/docs) ·
[model info](https://hj27xl9ye7.execute-api.us-east-1.amazonaws.com/model-info) ·
[health](https://hj27xl9ye7.execute-api.us-east-1.amazonaws.com/health). Scoring needs an API key; to try it without one, [run it locally](#run-it).

![Unchanged loans raise no alert. With every income cut by 40%, the alert fires, GitHub Actions opens an issue, and the next clean run closes it.](docs/drift-alert.gif)

*A drift drill: real loans, with every income cut by 40% on purpose. The same drill in GitHub Actions opened [issue 3](https://github.com/Ohiani1/loan-default-project/issues/3).*

## How it works

![Architecture: training, CI and deployment in GitHub Actions, serving on AWS, daily drift check](docs/architecture.svg)

| Part | What it does | Notes |
|---|---|---|
| `training/` | Pinned data, time-ordered cross-validation, MLflow registry, promotion rule, one-command rollback | [training.md](docs/training.md) |
| `serving/` | FastAPI: `/predict`, `/predict/batch`, `/health`, `/model-info`. Strict validation, and a log of every prediction | [serving.md](docs/serving.md) |
| `monitoring/` | Drift and data quality report, the alert, drills, Grafana dashboard | [monitoring.md](docs/monitoring.md) |
| `infra/`, `.github/workflows/` | Terraform for AWS. CI, deploy, drift, retrain and teardown workflows | [deployment.md](docs/deployment.md) |
| `tests/` | Unit, data, model quality and load tests | |

**The quality gate** runs on every pull request. It scores the committed model on 375,543 loans from 2015, compares it with the one on `main`,
and retrains with the code in the pull request. Cutting the model to 5 trees fails the build: PR-AUC 0.314, where the limit was 0.327.

## Results

| On loans issued in 2015, after the training period | Model | Guessing |
|---|---|---|
| PR-AUC | **0.329** | 0.202 |
| ROC-AUC | 0.671 | 0.500 |

The model is modest, at 1.6 times guessing. The dataset leaves out the lender's own interest rate and grade, because those already contain a
risk estimate, and what is left predicts default only weakly. Logistic regression comes within 0.005 of LightGBM in cross-validation.

**Why PR-AUC.** One loan in five defaults, so approving everyone is 80% accurate and useless. PR-AUC measures how well the model ranks the defaults,
the class that costs money. Recall alone would reward declining everyone. A **false negative** is a loan that is approved and then defaults, which loses much of the
principal. A **false positive** is a good borrower declined, which loses only the interest. I **assume** the first costs 3 times the second, since the data has no amounts to
measure it from. At the threshold that follows, the model catches 38% of defaults, declines 22% of loans, and costs 14% less than the best policy without a model.
[Other ratios](docs/training.md#why-pr-auc) change those numbers a lot.

**Load test**, on a 4-core cloud machine and **not on AWS**, with the container limited to its AWS size of 0.25 vCPU:

| Requests per second | p50 | p95 |
|---|---|---|
| 10 (the live rate limit) | 13 ms | 132 ms |
| 15 | 13 ms | 493 ms |
| 20 | 844 ms | 2,839 ms |

## What broke

1. **A repeated deployment took the live API down for over two hours.** Terraform misread one empty setting as changed, so each run
   recreated the registry that tells API Gateway where the container is. The first deployment worked. The second left the API answering 500.
   Terraform now ignores that setting, and the deployment test wants 10 good answers in a row. [PR 5](https://github.com/Ohiani1/loan-default-project/pull/5)
2. **The drift tool missed a 40% drop in everyone's income.** Evidently scored it 0.02, where 0.2 raises an alert. It uses bins of equal width, and a few
   incomes in the millions pushed nearly everyone into one bin. Bins from the training deciles give 0.69. [Details](docs/monitoring.md#why-the-psi-is-not-evidentlys-own)
3. **CI was skipped on `main` after the first merge.** GitHub Actions treats a missing input as equal to `'0'`, which the workflow read as "pause, no checks needed".
   Nothing bad shipped, because AWS was not connected yet. [PR 2](https://github.com/Ohiani1/loan-default-project/pull/2)
4. **8% of load test requests got no answer.** The server closed connections after 5 idle seconds, just as new requests arrived on them. It now waits 75, and the same test loses none.
5. **The rate limit allowed more than the container could handle.** At the original 20 requests a second, answers took seconds. The load test showed it, and the limit is now 10.

## Tradeoffs

- **MLflow** keeps runs, versions and promotion in one open-source tool. It runs locally, so the API never depends on it: the winning model is exported to git and built into the image.
- **ECS Fargate, not Kubernetes.** This is one service with one container. An EKS control plane alone costs $73 a month, five times the whole bill.
- **Retraining is started by hand.** Drift shows that inputs changed, not that new loan outcomes exist. Retraining on the same data gives the same model.
- **At 100 times the traffic**, 1,000 requests a second: about 14 vCPUs with autoscaling, a load balancer because API Gateway's fee per request would pass $2,000 a month,
  and prediction logs in Parquet instead of JSON.

[All decisions, and what each one costs](docs/architecture.md)

## Cost

About **$14 a month** at demo traffic: $9.01 for the container, $3.65 for its public address, and about $1 for the rest.
Pausing it cuts that to about $1. ARM containers would save 20% of the container's cost, and Lambda would cost close to nothing, with some seconds' wait on the first request.
[Breakdown](docs/deployment.md#monthly-cost)

## Run it

```bash
docker compose up --build                           # the API, at http://localhost:8000/docs, no key needed

pip install -e ".[dev]"
python -m training.data                             # download (170 MB), verify, validate, split
python -m training.train                            # compare models, register, try to promote; about 2 minutes
python -m training.registry list
python -m training.registry promote 2               # only if it beats the champion
python -m training.registry rollback                # back to the previous champion
python -m training.registry export models/champion  # after each promotion or rollback
python -m training.describe                         # refresh docs/schema.md
mlflow ui --backend-store-uri sqlite:///mlflow.db

python -m training.quality_gate                     # the same gate CI runs
pytest && ruff check .

python -m monitoring.drill income_drop              # the drill in the GIF
docker compose --profile monitoring up --build      # Grafana at http://localhost:3000
k6 run -e RATE=5,10,15,20 tests/load/predict.js     # load test
```

Settings, including the seed, are in `training/config.yaml`.

## Limits

- The data holds only finished loans, and some 60-month loans from 2014 and 2015 had no time to finish, so [default rates are probably somewhat high](docs/training.md#split-by-date).
- The daily check needs 1,000 scored loans in a week to judge drift. A demo API rarely gets that many, so drills are what prove the alert works.
- One container means that a crash takes the API down until AWS replaces it.
- This is a demonstration. Real lending decisions would need a fair-lending review, among much else.

Data: [Lending Club loan dataset for granting models](https://zenodo.org/records/11295916), CC BY 4.0.
