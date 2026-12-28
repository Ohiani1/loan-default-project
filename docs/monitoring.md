# Monitoring notes

| What | Where | Runs |
|---|---|---|
| Drift and data quality, with a GitHub issue as the alert | `monitoring/report.py`, `monitoring/alert.py` | Every morning in GitHub Actions, once the API is on AWS |
| Drills: made-up problems that prove the alert works | `monitoring/drill.py` | On every pull request, and by hand |
| Speed, errors and volume of the running API | Prometheus and Grafana | Locally, with Docker |
| Retraining | `training/retrain.py` | By hand |

## Drift

Each run compares the last 7 days of logged predictions with 20,000 of the champion's own training loans.
Those are exported with the model, as `models/champion/reference.parquet`, so a new champion or a rollback brings its own reference.
Every input is checked, and so is the predicted probability.

**PSI, not a KS test.** With thousands of loans, a KS test calls every small difference significant. On loans from early 2016 it
gives debt-to-income a p-value of 10⁻³⁷, although its PSI is only 0.07. PSI measures how big a change is, not how certain it is.

**The limits, 0.1 to warn and 0.2 to alert, are the usual ones.** They were checked against this data:

| Comparison with the training sample | Largest PSI of any feature |
|---|---|
| Other loans from the same period, 5,000 of them | 0.01 |
| The same, but only 1,000 loans | 0.06 |
| Real loans from the first quarter of 2016 | 0.07 |
| Real loans from the last quarter of 2018 | 0.18 |
| Every income 40% lower | 0.69 |

Fewer than 1,000 loans gives "not enough data" instead of a verdict. That is shown as such, and never as healthy.

**The 2016 to 2018 numbers need care.** The dataset holds only finished loans, so its later years contain just the loans that
ended early. Part of that slow rise is this selection, not a change in borrowers.

### Why the PSI is not Evidently's own

Evidently cuts a feature into bins of equal width. Incomes go up to 7.5 million, so nearly all of them land in one bin,
and Evidently's PSI for a **40% drop in everyone's income is 0.02**, which is no drift at all.
`monitoring/drift.py` uses the training deciles as bins and gets 0.69. A test covers this.

Evidently still draws the interactive page, with this PSI plugged in, so the page and the alert always agree.
It has an environment of its own because version 0.7.23 does not import under pandas 3, which the model was saved with.

## Data quality

The API refuses bad requests, so they never reach the prediction log. The report counts them from the rejection log, by field:
nulls, missing or unexpected fields (a schema change), wrong types, values out of range and unknown categories.
It alerts when 5% of requests are refused, even if nothing was scored at all.

Valid values can still be wrong, so it also alerts when 5% of a feature's values lie outside what training saw.

## The alert

The alert is a GitHub issue assigned to the repository's owner, so GitHub sends the email and there is no extra account or secret.
One issue stays open for as long as the problem lasts. Later runs update it, and it closes itself when a run is clean.
"Not enough data" changes nothing. **A quiet week can therefore hide a broken log**, and the workflow's summary is where that shows.

The repository is public, and so are the issue and the report. They hold totals only, never a single applicant's data.
With real applicants, both belong in a private place.

GitHub switches off scheduled workflows after 60 days without activity in a public repository.

## Drills

```bash
python -m training.data                   # once, for real loans to send
python -m monitoring.drill income_drop    # starts the API, sends 5,000 loans, writes reports/
python -m monitoring.alert reports --drill income_drop --dry-run   # shows the issue
```

| Scenario | What is changed | Result |
|---|---|---|
| `none` | Nothing: loans from early 2016 | Quiet, highest PSI 0.07 |
| `income_drop` | Every income is 40% lower | Alert: income 0.69, predicted probability 0.27. Declined loans go from 21% to 38% |
| `monthly_income` | 40% of requests send monthly income as annual | Alert: income 0.70. Every value is valid, so the API accepts them all |
| `bad_fields` | About 15% of requests have a null, a renamed field or an impossible value | Alert on refused requests, no drift |

[Issue 3](https://github.com/Ohiani1/loan-default-project/issues/3) is a real one: a drill opened it, and a clean run closed it.
CI runs the first two on every pull request. To open a real issue, labelled as a drill, use **Actions > Drift report > Run workflow**.

## Retraining

**Retraining is started by hand** (Actions > Retrain). Drift raises the question, and a person answers it. The other two options are worse here:

- **Triggered by drift:** drift shows that inputs changed, not that newer loans have finished. A loan's outcome is known up to
  five years later. Without new outcomes, retraining uses the same data and the same seed and gives the same model: tried here, the
  PR-AUC changed by 0.0000. And if the cause is a broken caller, the model would learn from the bug.
- **On a schedule:** the dataset is a fixed file, so there is nothing new to learn each month.

If newly finished loans arrived regularly, a quarterly schedule would be the better choice. The same workflow would do it, with a `schedule` line.

The workflow trains all candidates and applies the usual promotion rule against the committed champion. If the new model wins, it pushes a branch.
Opening a pull request from that branch runs the quality gate, and merging it deploys the model. Nothing reaches production unreviewed.

To train on new data, change `data/manifest.yaml` and the dates in `training/config.yaml` first.

## Service metrics

```bash
docker compose --profile monitoring up --build   # Grafana at http://localhost:3000, no login
```

![Grafana during a load test, with bad requests and then an income drop sent on purpose](grafana.png)

The dashboard shows latency percentiles, requests by status, the share of loans declined, and predictions that could not be logged.
It runs locally only. On AWS, `/metrics` is closed to the internet, and running Prometheus and Grafana there would add a second always-on service to pay for.
Drift is not in Prometheus, because it is computed once a day from the logs.

## Load test

```bash
docker run -d -p 8000:8000 --cpus 0.25 --memory 512m loan-default-api   # the size it has on AWS
k6 run -e RATE=5,10,15,20 tests/load/predict.js
```

One loan per request to `POST /predict`, 30 seconds at each rate, measured on 28 December 2026. k6 and the API ran on the same 4-core cloud
machine (Intel Xeon at 2.1 GHz), each container on its own core, so **these times leave out the network, API Gateway and Fargate's own CPU**.
Repeat it on AWS before quoting numbers for the live service.

| Container | Requests per second | p50 | p95 | p99 | Failed |
|---|---|---|---|---|---|
| **0.25 vCPU (AWS size)** | 5 | 13.5 ms | 135 ms | 143 ms | 0 |
| | **10** | **13.2 ms** | **132 ms** | **227 ms** | **0** |
| | 15 | 12.8 ms | 493 ms | 598 ms | 0 |
| | 20 | 844 ms | 2,839 ms | 3,146 ms | 0 |
| **0.5 vCPU** | 20 | 12.2 ms | 29.6 ms | 89.5 ms | 0 |
| | 30 | 11.2 ms | 79.0 ms | 151 ms | 0 |
| | 40 | 11.2 ms | 487 ms | 647 ms | 0 |
| **1 vCPU** | 50 | 10.9 ms | 17.5 ms | 47.0 ms | 0 |
| | 75 | 10.4 ms | 118 ms | 360 ms | 0 |
| | 90 | 10.9 ms | 162 ms | 327 ms | 0 |

Above that, 1 vCPU levels off at about 87 requests per second in an earlier run, and answers take over a second.

What it showed:

- **The AWS rate limit was too high.** API Gateway let 20 requests per second through, and at that rate a 0.25 vCPU container
  falls behind and answers in seconds. The limit is now 10. Doubling the CPU handles 30.
- **Requests were being dropped.** At 20 per second, 8% got no answer. Uvicorn closes a connection that has been idle for 5 seconds, and
  requests sent at that moment were lost. It now waits 75 seconds, and the same test loses none.
- **Preparing the input takes most of the time.** Of about 9 ms to score a loan, 8 are scikit-learn's preprocessing on a one-row
  table, and under 1 is LightGBM. Batches share that cost, so `/predict/batch` is far cheaper per loan. That is also the first thing to
  improve for more traffic.

Don't run it against the live API. Its made-up loans would land in the prediction log and set off the drift alert.
