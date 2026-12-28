# Loan default platform

Predicts loan default from application data. Training, serving, CI/CD and monitoring are all here.

## Run it

```bash
pip install -e ".[dev]"
python -m training.data                             # download, verify, validate, split
python -m training.train                            # compare models, register, try to promote
python -m training.describe                         # refresh docs/schema.md
python -m training.registry list
python -m training.registry promote 2               # only if it beats the champion
python -m training.registry rollback                # back to the previous champion
python -m training.registry export models/champion  # model folder for the API
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest && ruff check .
```

The raw file is about 170 MB, and training takes about two minutes on 4 cores.
Settings, including the seed, are in `training/config.yaml`. The reasoning is in [docs/training.md](docs/training.md).

## Serve it

```bash
python -m training.registry export models/champion  # after each promotion or rollback
docker compose up --build                           # http://localhost:8000/docs
uvicorn serving.app:app --reload                    # or without Docker
```

Endpoints, validation and the prediction log are described in [docs/serving.md](docs/serving.md).

## Ship it

Every pull request runs lint, tests, data checks, a Docker build, and a model quality gate that fails if the model gets worse.
Merging to `main` deploys to AWS. Setup, cost and rollback are in [docs/deployment.md](docs/deployment.md).

```bash
python -m training.quality_gate                     # the same gate CI runs
```

## Watch it

A daily job compares live loans with the training data and opens a GitHub issue when they drift apart, or when too many requests are refused.
Limits, retraining and load test results are in [docs/monitoring.md](docs/monitoring.md).

```bash
python -m monitoring.drill income_drop              # make incomes drop 40%, and see the alert
docker compose --profile monitoring up --build      # Grafana at http://localhost:3000
k6 run -e RATE=5,10,15,20 tests/load/predict.js     # load test
```

Data: [Lending Club loan dataset for granting models](https://zenodo.org/records/11295916), CC BY 4.0.
