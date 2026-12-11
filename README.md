# EGT309 Project: Predicting Machine Maintenance

**Group name:** `<FILL IN: group name>`

**Group members:**

| Name | Role |
|---|---|
| `<FILL IN: member 1>` | `<e.g. Docker, ML pipeline>` |
| `<FILL IN: member 2>` | `<e.g. EDA, data cleaning, feature importance>` |

## 1. Overview

A company collects sensor readings from 50 machines. The goal is to predict `maintenance_required` (0 = no, 1 = yes) so that maintenance can be scheduled before a machine fails. The project has two parts:

- **Task 1, EDA:** `eda.ipynb` explores the data and explains what drives the target.
- **Task 2, ML pipeline:** `.py` files that ingest the data from SQLite, clean it, engineer features, train and tune four models (three single models and one combined voting model), evaluate them and save the best one. The pipeline is configured through `config.yaml` and runs in Docker.

## 2. Project structure

```
.
├── eda.ipynb                  Task 1: exploratory data analysis (run top to bottom, outputs saved)
├── config.yaml                every pipeline setting (paths, split, features, tuning grids, ...)
├── run.sh                     one command that runs the whole pipeline
├── requirements.txt           packages for the development image (JupyterLab + pipeline)
├── requirements-pipeline.txt  packages for the pipeline image (pipeline only)
├── Dockerfile                 DEVELOPMENT image: JupyterLab with autocomplete
├── Dockerfile.pipeline        DEPLOYMENT image: runs the ML pipeline
├── overrides.json             JupyterLab autocomplete settings used by the development image
├── data/
│   └── proj_machine_readings.csv   the raw data (data/machines.db is created by the pipeline)
├── src/
│   ├── data_loader.py         class DataLoader        CSV -> SQLite -> DataFrame (SQL query)
│   ├── preprocessing.py       class Preprocessor      cleaning, feature engineering, train/test split
│   ├── models/                class ModelTrainer      one file per model, tuned with cross-validation
│   │   ├── __init__.py            exports ModelTrainer (main.py imports it from here)
│   │   ├── base.py                class BaseModel         shared settings and cross-validated grid search
│   │   ├── logistic_regression.py class LogisticRegressionModel
│   │   ├── random_forest.py       class RandomForestModel
│   │   ├── gradient_boosting.py   class GradientBoostingModel
│   │   ├── voting_ensemble.py     class VotingEnsembleModel   the combined model (averages the three above)
│   │   └── trainer.py             class ModelTrainer      trains the three models, then the combined one
│   ├── evaluate.py            class Evaluator         precision, recall, F1, PR-AUC, ROC-AUC
│   ├── feature_importance.py  class FeatureImportance permutation importance (CSV + charts)
│   ├── leakage_check.py       class LeakageCheck      proves why derived columns are excluded
│   └── main.py                class MaintenancePipeline  runs every step in order
└── saved_model/               best_model.joblib, results.json, feature importance and leakage check outputs
```

## 3. Who wrote which `.py` file

| File | Written by |
|---|---|
| `src/data_loader.py` | `<FILL IN>` |
| `src/preprocessing.py` | `<FILL IN>` |
| `src/models/__init__.py` and `src/models/trainer.py` | `<FILL IN>` |
| `src/models/base.py` | `<FILL IN>` |
| `src/models/logistic_regression.py` | `<FILL IN>` |
| `src/models/random_forest.py` | `<FILL IN>` |
| `src/models/gradient_boosting.py` | `<FILL IN>` |
| `src/models/voting_ensemble.py` | `<FILL IN>` |
| `src/evaluate.py` | `<FILL IN>` |
| `src/feature_importance.py` | `<FILL IN>` |
| `src/leakage_check.py` | `<FILL IN>` |
| `src/main.py` | `<FILL IN>` |

Use of generative AI is disclosed in each member's individual GenAI Use Declaration.

## 4. How to run the pipeline

The pipeline reads `data/proj_machine_readings.csv`, imports it into SQLite, trains and evaluates the models, and writes its outputs to `saved_model/`. A full run takes about 5 minutes. Run every command from the project's main folder.

### 4.1 With Docker (deployment image, recommended)

Requires Docker Desktop.

```powershell
docker build -f Dockerfile.pipeline -t egt309-pipeline .
docker run --rm -v "${PWD}/saved_model:/app/saved_model" egt309-pipeline
```

The second command starts the container, runs `run.sh`, and saves the outputs to your local `saved_model/` folder (the `-v` option links that folder into the container). On macOS or Linux use `$(pwd)` instead of `${PWD}`.

### 4.2 With the development image

```powershell
docker build -t egt309-ml-za .
docker run --rm -v "${PWD}:/app" egt309-ml-za bash run.sh
```

### 4.3 Without Docker

```bash
pip install -r requirements-pipeline.txt
bash run.sh                  # or: python src/main.py
```

### 4.4 Changing settings

All settings live in `config.yaml`; no code needs to change to run a new experiment. Examples:

- split size and random seed: `split`
- which inputs the models use: `features.numeric_features` (for example, add `humidity` back to test the EDA's claim that it is noise)
- which experiments run: `experiments` (the second one adds `predicted_remaining_life`)
- model settings to search: `models`
- cross-validation folds and tuning metric: `tuning`
- decision threshold for a "needs maintenance" prediction: `evaluation.threshold`

To run with another settings file: `python src/main.py --config my_config.yaml`.

## 5. Starting the Docker development environment

Requires Docker Desktop. From the project's main folder:

```powershell
docker build -t egt309-ml-za .
docker run --rm -p 8888:8888 -v "${PWD}:/app" egt309-ml-za
```

Open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal, then open `eda.ipynb`. The folder is shared with the container, so your edits are saved on your computer. Autocomplete is switched on by default (JupyterLab completer plus `jupyterlab-lsp` with `python-lsp-server`): suggestions appear as you type, for example `pd.read_` offers `read_csv`.

## 6. EDA summary: key findings

The full analysis, with charts and the reasoning behind each step, is in `eda.ipynb`.

| # | Finding | Evidence |
|---|---|---|
| 1 | The data is complete except one column | 100,000 rows, 13 columns, 50 machines, one reading per minute (1 Jan to 11 Mar 2025), no duplicate rows |
| 2 | `temperature` is 14% missing, and the gaps look random | Missing rate is about 14% in every group; chi-square p-values 0.31 to 0.90 |
| 3 | 6.7% of `vibration` readings are negative, which is physically impossible | The share is about 6.7% in every status, failure-type and maintenance group (p > 0.5); the skew goes from -2.19 to 0.01 after taking the absolute value |
| 4 | The target is imbalanced | 19.7% of readings need maintenance; always predicting "no" would be 80.3% accurate |
| 5 | Machine and time carry no signal | Maintenance rate by machine p = 0.238, by hour p = 0.35 |
| 6 | Humidity, pressure and energy look like noise | Flat distributions, correlation about 0 with the target, mutual information about 0, sensors uncorrelated with each other (all absolute correlations at most 0.01) |
| 7 | `anomaly_flag` is a simple rule | It is 1 when temperature is above 90 °C or vibration size is above 80 mm/s; all 5,832 readings above 90 °C are flagged; only 5 of 86,000 rows with a known temperature disagree, all exactly on a threshold |
| 8 | Some derived columns give away the answer | `downtime_risk` is a copy of `anomaly_flag`; `machine_status` = 2 and every fault `failure_type` always mean maintenance |
| 9 | The target follows a hidden rule | `maintenance_required` = anomaly OR failure OR `predicted_remaining_life` below 20 hours, true for 100% of rows |
| 10 | Sensors can only explain part of the target | 45.3% of maintenance events are sensor anomalies, 46.4% are failures not visible in the sensors, 8.4% come from low remaining life only; 922 anomalies are hidden because the temperature is missing |

## 7. Data cleaning and engineered features

**Cleaning decisions (and why)**

- **Negative vibration: use the absolute value, delete nothing.** The negatives are random sign errors (same share everywhere), and `anomaly_flag` treats a negative and a positive reading of the same size identically, so the size is still a valid reading. Imputing instead would replace 6,703 recoverable readings with one repeated value.
- **Missing temperature: fill with the median, learned from the training rows only.** The EDA hid 14% of known temperatures and compared fills: mean and median gave the same error (RMSE 9.99, MAE 8.01), so we use the median because it is robust to extreme values. The median is computed inside the sklearn `Pipeline`, so cross-validation and the test set never influence it.
- **Outliers are kept.** The IQR rule finds outliers only in temperature and vibration size; every high outlier is flagged as an anomaly, so these are real overheating or vibration events, not recording errors.

**Engineered features**

| Feature | How it is built | Why |
|---|---|---|
| `vibration_abs` | absolute value of `vibration` | removes the random sign errors and keeps all rows |
| `temp_missing` | 1 if temperature was blank, else 0 | tells a model when the temperature was filled in rather than measured |
| `temp_over_90` | 1 if temperature is above 90 °C | makes the anomaly threshold found in the EDA explicit, so even a linear model can use it |
| `vib_abs_over_80` | 1 if `vibration_abs` is above 80 | makes the vibration threshold explicit |

**Inputs that are not used, and why**

- `machine_status`, `failure_type`, `anomaly_flag`, `downtime_risk`: they give away the answer (section 13 shows how much). `Preprocessor.get_feature_columns` stops the run with an error if any of them is added to the inputs.
- `humidity`, `pressure`, `energy_consumption`: noise-like in the EDA (the leakage check below confirms they add nothing).
- `machine_id` and time: no effect on the target.
- `predicted_remaining_life` is used only in the second experiment, because it is a prediction made by another system.

## 8. Pipeline design

`main.py` creates one object per step and runs them in order. Each class has one job, and all settings come from `config.yaml`.

1. **Ingest** (`DataLoader`): import the CSV into SQLite, then fetch the table back with a SQL query.
2. **Clean and engineer** (`Preprocessor.add_features`).
3. **Split** (`Preprocessor.split`): 80% train, 20% test, stratified so both keep the 19.7% positive share, fixed seed.
4. **Train and tune** (`ModelTrainer`): three single models, each tuned by cross-validated grid search on the training rows, then a combined voting model built from those three.
5. **Evaluate** (`Evaluator`): scores on the test rows, which are used only here.
6. **Explain** (`FeatureImportance`): permutation importance.
7. **Save**: the best sensors-only model goes to `saved_model/best_model.joblib` together with the list of inputs it expects.

Two experiments run, so both numbers can be reported:

- `sensors_only` (main result): the five sensor-based inputs.
- `with_remaining_life`: the same inputs plus `predicted_remaining_life`.

## 9. Choice of models and tuning

Four models are trained: three single models with different strengths, and one combined model.

- **Logistic regression** is a simple, explainable baseline. It shows what a straight-line rule can do once the threshold features are provided.
- **Random forest** is many decision trees voting. Trees handle the sharp thresholds (90 °C, 80 mm/s) found in the EDA, and they need little tuning.
- **Gradient boosting** (`HistGradientBoostingClassifier`) builds trees one after another, each correcting the previous one. It is strong on tabular data and fast on 100,000 rows.
- **Voting ensemble** (the combined model) averages the predicted probabilities of the three models above (soft voting). It is built from the best settings already found for each of them, so it is trained last, and the only thing it tunes is how much weight each member gets. Combining models helps when they make different mistakes, so it is included to test whether that happens here.

Because only 19.7% of rows are positive, every model uses `class_weight="balanced"`, so the rare class counts more during training.

**Tuning:** `GridSearchCV` tries every combination in the grids in `config.yaml` (3, 4 and 8 combinations for the three single models, and 3 weight options for the voting ensemble) with 3-fold stratified cross-validation, scored by PR-AUC. Grid search is suitable because the grids are small, and stratified folds keep the class balance in every fold. The best model is selected by its cross-validation score on the training rows, not by the test score, so the test set stays untouched until the final report.

| Experiment | Model | Best settings found | CV PR-AUC (training rows) |
|---|---|---|---|
| sensors_only | Logistic regression | `C=1.0` | 0.6121 |
| sensors_only | Random forest | `max_depth=10`, `min_samples_leaf=20`, `n_estimators=200` | 0.6139 |
| sensors_only | Gradient boosting | `learning_rate=0.05`, `max_depth=5`, `max_iter=200` | 0.6122 |
| with_remaining_life | Logistic regression | `C=0.1` | 0.6810 |
| with_remaining_life | Random forest | `max_depth=10`, `min_samples_leaf=20`, `n_estimators=200` | 0.6999 |
| with_remaining_life | Gradient boosting | `learning_rate=0.05`, `max_depth=5`, `max_iter=200` | 0.6995 |
| sensors_only | Voting ensemble | `weights=[1, 2, 2]` (logistic, forest, boosting) | 0.6138 |
| with_remaining_life | Voting ensemble | `weights=[1, 1, 1]` | 0.7008 |

The voting ensemble's members use the settings in the rows above, which were chosen on the same cross-validation folds, so its CV score is slightly optimistic. The test-set results below are not affected.

## 10. Choice of metrics

The system is an alert system meant to avoid unscheduled downtime, so a missed maintenance case (false negative) is the costly mistake, while a false alarm costs an unnecessary inspection.

- **Recall** answers "of the machines that needed maintenance, how many did we catch?"
- **Precision** answers "when we raised an alert, how often was it real?"
- **F1** balances the two.
- **PR-AUC** judges the model across all possible alert thresholds and is the right summary for a rare positive class. It is also the tuning metric.
- **ROC-AUC** is reported as a secondary ranking measure.
- **Accuracy is not used**: always predicting "no maintenance" already scores 80.3%.

## 11. Results

Scores on the 20,000 test rows the models never saw (threshold 0.5):

**Main result: sensors only**

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 1.000 | 0.407 | 0.579 | 0.615 | 0.724 |
| Random forest | 0.943 | 0.412 | 0.574 | 0.618 | 0.729 |
| Gradient boosting | 0.988 | 0.408 | 0.578 | 0.614 | 0.725 |
| Voting ensemble | 0.988 | 0.408 | 0.578 | 0.617 | 0.727 |

**With `predicted_remaining_life`**

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.768 | 0.487 | 0.596 | 0.684 | 0.771 |
| Random forest | 0.934 | 0.553 | 0.695 | 0.702 | 0.773 |
| Gradient boosting | 0.934 | 0.553 | 0.694 | 0.703 | 0.777 |
| Voting ensemble | 0.938 | 0.553 | 0.696 | 0.702 | 0.774 |

- With sensors only, precision is very high but recall is about 0.41 for all four models. The models score almost the same (PR-AUC differences under 0.01 on a single split are not meaningful), because there is nothing more in the sensors to learn (see section 12).
- The voting ensemble does not beat the best single model (PR-AUC 0.617 against 0.618 sensors-only and 0.702 against 0.703 with remaining life). Combining models only helps when they make different mistakes, and here all of them miss the same events, the failures and low-remaining-life cases that the sensors cannot show.
- Adding `predicted_remaining_life` raises recall to about 0.55 for the random forest and gradient boosting. That column comes from another system and may partly encode the answer, so the sensors-only model is the main result.
- The best sensors-only model, saved to `saved_model/best_model.joblib`, is chosen by cross-validation score. It is the random forest (CV PR-AUC 0.6139, against 0.6138 for the voting ensemble). With remaining life, the voting ensemble has the highest cross-validation score (0.7008), but only the first experiment's model is saved. All numbers are in `saved_model/results.json`.

## 12. Why recall stops at about 41% with sensors only

The EDA showed the target is `machine_status == 2` OR `anomaly_flag == 1` OR `failure_type != "Normal"` OR remaining life below 20 hours. Only the anomaly part is visible in the five sensors: 45.3% of maintenance events. Of those anomalies, 922 are hidden because the temperature reading is missing and the vibration is normal, so the detectable share is (8,916 − 922) / 19,697 = **40.6%**. The rest are machine failures (46.4% of events) and low remaining life (8.4%), which the sensors do not show. A simple rule, "temperature above 90 or vibration above 80", reaches the same recall (0.407) at precision 1.0, which matches what the trained models reach. This is a limit of the data, not of the models.

## 13. Leakage check

`src/leakage_check.py` trains a quick model on the sensor inputs and adds the derived columns one at a time (test set, threshold 0.5):

| Inputs | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| sensors only (our main model) | 0.988 | 0.408 | 0.578 | 0.882 |
| sensors + machine_status | 1.000 | 0.874 | 0.933 | 0.975 |
| sensors + failure_type | 1.000 | 0.782 | 0.878 | 0.957 |
| sensors + anomaly_flag | 0.984 | 0.457 | 0.624 | 0.892 |
| sensors + downtime_risk | 0.984 | 0.457 | 0.624 | 0.892 |
| sensors + remaining life + all derived columns | 1.000 | 1.000 | 1.000 | 1.000 |

Handing the model `machine_status` lifts recall from 0.41 to 0.87, and handing it every derived column gives a perfect score. A perfect score on a task whose sensors only explain about 41% of the events means the model is reading the answer, not predicting it. `machine_status = 2` means the machine has already failed, so it cannot be known before the failure the alert is supposed to prevent. These columns are therefore excluded from the inputs.

Run it with `python src/leakage_check.py`, or with Docker:

```powershell
docker run --rm -v "${PWD}/saved_model:/app/saved_model" egt309-pipeline python src/leakage_check.py
```

## 14. Key features (permutation importance)

For each input, we shuffle its values in the test set and measure how much PR-AUC drops. A bigger drop means the model depends on that input more. The method works the same way for all four models, so results are comparable. Results are in `saved_model/feature_importance.csv` and the `feature_importance_*.png` charts.

**Sensors only (main experiment)**

- **Temperature is the strongest signal.** `temp_over_90` is the top feature for logistic regression (0.40) and gradient boosting (0.34). The random forest splits the importance between `temperature` (0.11) and `temp_over_90` (0.07), because the two carry nearly the same information.
- **Vibration is the second signal.** `vib_abs_over_80` matters for logistic regression (0.10) and gradient boosting (0.05), which supports the 80 mm/s threshold found in the EDA. The random forest uses `vibration_abs` (0.026) instead of the flag (0.004).
- **`temp_missing` has a small effect** (0.021 for logistic regression, 0.017 for gradient boosting, 0.014 for the random forest).
- **The voting ensemble** shows the same order but smaller drops, because it averages three models and shuffling one input only disturbs part of the average: `temp_over_90` 0.160, `vib_abs_over_80` 0.027, `temp_missing` 0.016, `temperature` 0.007 and `vibration_abs` 0.002.
- The standard deviations over repeated shuffles are small (no larger than about 0.003), so the rankings are stable.

**With `predicted_remaining_life`**

- It is the top feature for the random forest (0.29) and gradient boosting (0.32). For logistic regression `temp_over_90` stays on top (0.27, against 0.08 for remaining life).
- Recall rises from about 0.41 to 0.55 for those two models.

**Takeaway:** machines running hot (above 90 °C) or with high vibration (above 80 mm/s) are the most likely to need maintenance.

## 15. Using the saved model

```python
import joblib                                    # loads the saved model
import pandas as pd                              # builds the example input table

bundle = joblib.load("saved_model/best_model.joblib")   # a dictionary with the model and its settings
print(bundle["model_name"], bundle["experiment"])        # which model won, and from which experiment
print(bundle["feature_columns"])                         # the exact inputs it expects, in order

# One example reading: 95 °C is above the 90 °C threshold, so maintenance is likely
reading = pd.DataFrame([{"temperature": 95.0, "vibration_abs": 50.0, "temp_missing": 0,
                         "temp_over_90": 1, "vib_abs_over_80": 0}])[bundle["feature_columns"]]
print(bundle["model"].predict(reading))                  # 1 = needs maintenance, 0 = fine
```

## 16. Limitations

- With sensors only, about 59% of maintenance events cannot be detected, because failures and low remaining life are not visible in the five sensors. Better data (for example maintenance logs or earlier warning signals) is needed to go further.
- Scores come from a single stratified train/test split.
- The voting ensemble gives no gain over the best single model, because the limit is in the data and not in the model choice.
- The 0.5 decision threshold is a default; a different threshold trades precision for recall and can be set in `config.yaml`.
