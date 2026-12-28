# Serving design notes

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores one loan |
| `POST /predict/batch` | Scores 1 to 1,000 loans, sent as `{"loans": [...]}` |
| `GET /health` | Answers 200 once the model is loaded |
| `GET /model-info` | Version, training date, holdout metrics, threshold, data checksum |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Interactive documentation, with every field and its limits |

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "revenue": 62000, "dti_n": 16.8, "loan_amnt": 12000, "fico_n": 692,
  "emp_length": "5 years", "purpose": "debt_consolidation",
  "home_ownership_n": "RENT", "addr_state": "CA"}'
```

The decision is `decline` when the default probability is at or above the threshold in `model_card.json`.
Training sets that threshold from the cost ratio in `training/config.yaml`, so the API has no copy of it to go stale.

## Validation

The request model is built from `training/schema.py`, the same contract that training validates against.
A missing, null, out-of-range, non-finite or unknown value, a number sent as text, or an extra field gets a 422 that names it:

```json
{"message": "The request has 1 problem(s), so nothing was scored.",
 "errors": [{"field": "loans.2.fico_n", "problem": "Input should be less than or equal to 850"}]}
```

One bad loan rejects its whole batch. Scoring the rest would leave callers to notice a gap in the results.

## Prediction log

`PREDICTION_LOG_DIR` gets one JSON Lines file per UTC day of each kind:

- `predictions-*.jsonl`: one line per loan, with `timestamp`, `prediction_id`, `input`, `default_probability`, `decision`,
  `threshold`, `model_version`, `endpoint`, `batch_size` and `latency_ms` (time to score the whole request).
- `rejections-*.jsonl`: one line per rejected request, with each field, problem and offending value.
  Bad values never reach the prediction log, so data-quality checks have to count them here.

`serving.prediction_log.read_log(folder)` returns either one as a DataFrame, with inputs as `input.<feature>` columns.

- **If a log write fails, the prediction is still returned**, and `log_write_failures_total` goes up. A real lender, which must be able to
  explain each decision, might prefer to refuse.
- **A cloud container's disk is lost when it is replaced**, so with `PREDICTION_LOG_BUCKET` set, new lines are also copied to S3
  every minute and at shutdown. `read_log("s3://bucket")` reads them back.
- The logs hold applicants' income and credit score, so real ones would need access limits and a deletion date.

## Image

- The model is copied into the image. An image tag therefore fixes both code and model, and a rollback is running the previous tag.
  The cost is a new build for each promoted model. The champion is in git, so a build needs nothing else.
- A missing or incompatible model stops startup, so the health check never passes on a broken deploy.
- `serving/requirements.txt` pins the library versions that saved the model, and a test fails if the two differ.
  MLflow is not installed, because the export loads without it.
- One worker process per container. To scale, add containers: with several workers, `/metrics` would show only one of them at a time.
- With `API_KEY` set, scoring needs that key in the `X-API-Key` header. Without it the API is open, which suits only local use.
- The rate limit is in API Gateway, not in the API. See [deployment.md](deployment.md).
