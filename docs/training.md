# Training design notes

The full numbers are in [training_report.json](training_report.json). Feature definitions are in [schema.md](schema.md).

## Problem and data

The model predicts whether a loan will default, using only what is known when the borrower applies.
The data is the [Lending Club loan dataset for granting models](https://zenodo.org/records/11295916)
(Ariza-Garzón, Sanz-Guerrero and Arroyo Gallardo, CC BY 4.0): 1,347,681 finished loans issued from 2007 to 2018.
Its authors already removed the interest rate and loan grade, because the lender sets those from its own risk estimate.

`data/manifest.yaml` pins the file by md5. Preparation stops if the md5 differs, and every MLflow run records it.

## Split by date

| Split | Issued | Loans | Default rate | Used for |
|---|---|---|---|---|
| Train | Jun 2007 to Dec 2014 | 453,804 | 17.0% | Cross-validation, threshold, final fit |
| Holdout | 2015 | 375,543 | 20.2% | Final score and promotion |
| Live | 2016 to 2018 | 518,334 | 22.4% | Drift monitoring only |

A random split would let the model learn from loans issued after the ones it is tested on.
Cross-validation follows the same rule: four folds, each trained on all earlier months and tested on the next six.

**Why training and evaluation stop at 2015.** The file holds only finished loans and ends in 2018.
A 2017 loan is in it only if it was paid off early or defaulted early, so recent years are not a fair sample.
Lending Club made 36-month and 60-month loans. The 36-month loans from 2015 had time to finish, but the 60-month loans from
2014 and 2015 did not, and the file has no term column to separate them. Default rates in those years are
therefore probably somewhat too high. Labels in the live split should not be used to judge the model.

## Why PR-AUC

About one loan in five defaults, so a model that approves everyone is about 80% accurate and useless.
PR-AUC measures how well the model ranks the defaults, the class that costs money, without fixing a threshold.
A model that guesses scores the default rate itself (0.170 in cross-validation, 0.202 on the holdout), so read PR-AUC
against that number. Recall alone was not used to choose a model, because declining everyone gives perfect recall.

A **false negative** is a loan approved that then defaults: the lender loses much of the principal.
A **false positive** is a good borrower declined: the lender loses the interest it would have earned.
The threshold is set by assuming that a false negative costs **3 times** as much as a false positive.
That ratio is an assumption. The dataset has no recovery or interest amounts to measure it from.
It is one line in `training/config.yaml`, and this is what it changes on the holdout:

| Assumed cost ratio | Threshold | Defaults caught (recall) | Loans declined | Cost against the best no-model policy |
|---|---|---|---|---|
| 2 to 1 | 0.331 | 12.8% | 6.2% | 3.9% lower |
| **3 to 1** | **0.243** | **38.0%** | **22.1%** | **14.1% lower** |
| 5 to 1 | 0.162 | 71.1% | 52.0% | 16.4% lower |

"No-model policy" means approving everyone or declining everyone, whichever is cheaper.

## Model comparison

| Model | PR-AUC, mean of 4 folds | ROC-AUC | Brier score (lower is better) |
|---|---|---|---|
| Baseline (guesses the default rate) | 0.1699 | 0.500 | 0.141 |
| Logistic regression, balanced weights | 0.2560 | 0.645 | 0.250 |
| Random forest, balanced weights | 0.2575 | 0.645 | 0.243 |
| LightGBM, balanced weights | 0.2611 | 0.648 | 0.243 |
| **LightGBM, no weights** | **0.2613** | **0.649** | **0.136** |

On the holdout, the winner scores a PR-AUC of **0.329** (1.63 times guessing) and a ROC-AUC of 0.671.

- **The models are close.** LightGBM leads logistic regression by 0.005, while scores vary by about 0.025 between folds.
  Application data alone limits how well defaults can be predicted. If explaining each decision mattered more
  than a small gain, logistic regression would be a fair choice.
- **Class weights did not help.** The two LightGBM versions tie on PR-AUC, but weighting distorts the probabilities,
  as the Brier score shows. Imbalance is handled by the metric and the cost-based threshold instead. The unweighted model's
  threshold of 0.243 is close to the 0.25 that a 3 to 1 cost ratio implies in theory, which suggests its probabilities are sound.

## No leakage

- Imputation, scaling and encoding sit inside the sklearn `Pipeline`, so each fold fits them on its own training rows.
- Models and thresholds are chosen on the training period only. Only the winner is scored on the holdout.
- The holdout is reused every time a new model is considered for promotion. After many attempts it becomes easier to
  beat by luck, so it should move forward when newer finished loans are available.

## Features left out

- `experience_c` is 1 for all but 25 of the 1,347,681 loans, so it carries no signal.
- `zip_code` can stand in for the race and income of an area, which is a fair-lending risk. `addr_state` is kept, but carries
  a weaker form of the same risk and would need a fair-lending review before real use.
- `title` and `desc` are free text. 91% of loans have no description.

## Registry, promotion and rollback

The winner of each training run is registered in MLflow as a new version of `loan-default`.
It becomes `champion` only if its holdout PR-AUC beats the current champion's by more than 0.002. Both models are scored again at
that moment on the same rows. `rollback` returns to the previous champion.

Models are saved with cloudpickle, which can run code when loaded, so only load models from this registry.

## For serving and monitoring

- `models/champion/` holds the exported model and `model_card.json` (version, training date, metrics, threshold, features).
  It needs no MLflow server, but the library versions should match `models/champion/model/requirements.txt`.
- `predict_proba(...)[:, 1]` is the default probability. Decline when it is at or above the card's threshold.
- The API should validate against `training/schema.py`. The pipeline itself tolerates nulls and unknown categories without an error.
- `docs/reference_stats.json` has the training distributions, and `data/processed/live.parquet` can be replayed as live traffic.
- Expect some real drift: `dti_n` never exceeds 40 in training, but reaches 999 in later loans.
