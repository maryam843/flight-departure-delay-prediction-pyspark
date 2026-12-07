# Flight Departure Delay Prediction with PySpark

[![CI](https://github.com/maryam843/flight-departure-delay-prediction-pyspark/actions/workflows/ci.yml/badge.svg)](https://github.com/maryam843/flight-departure-delay-prediction-pyspark/actions/workflows/ci.yml)

A PySpark MLlib study that predicts whether a 2024 US domestic flight will leave 15 or more minutes late, using only schedule information known before departure, and checks the result against a simple historical baseline and against later months.

## Key results

- **Random test split (977,141 flights):** Gradient Boosted Trees (GBT) reach AUC-ROC 0.7011 and AUC-PR 0.3815, against 0.6572 and 0.3130 for a baseline that uses the historical delay rate of each origin airport and scheduled hour.
- **Later months (train January to September, test October to December, 1,237,358 flights):** GBT scores AUC-ROC 0.6268 and the baseline 0.6278, so the model gives no real gain over the simple history table on future months.
- **Alert threshold 0.20, chosen on the validation split:** on the test set GBT flags 135,103 of 201,261 delayed flights (recall 0.6713) at precision 0.3135. At the default 0.50 its recall is 0.0775.
- **Main drivers (impurity importance):** scheduled departure time, origin airport, month, destination airport and carrier.

![GBT feature importance: scheduled departure time (dep_time_sin), origin, month and destination lead; distance is close to zero](figures/gbt_feature_importance.png)

**Tools:** Python, PySpark, Spark MLlib, pandas, NumPy, Matplotlib, seaborn, Jupyter, pytest, GitHub Actions

## Data

- **Source:** [Flight Delay Dataset 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024) (hrishitpatil), built from the US Bureau of Transportation Statistics (BTS) TranStats Airline On-Time Performance data for 2024.
- **Size:** `flight_data_2024.csv`, 7,079,081 rows x 35 columns, about 1.3 GB.
- **Licence:** CC0 (public domain).
- **Not in the repo** because of its size. The whole `data/` folder except its README is in `.gitignore`.
- **How to get it:** download the full file (not the sample file) from the Kaggle page and save it as `data/flight_data_2024.csv`, or set the `FLIGHT_DATA_PATH` environment variable to its location. Details and the columns used: [data/README.md](data/README.md).

## Approach

1. **Load and select:** read the CSV with an explicit schema and keep 11 columns: schedule fields known before departure, `dep_delay` for the label and `cancelled` for filtering.
2. **Clean and sample:** drop 96,315 cancelled flights (1.36%), then take a seeded 70% sample after a fixed repartition and sort, so the sample is the same on any machine. 4,888,168 flights are modelled (1,007,765 delayed, 3,880,403 on time). Every step prints a row count.
3. **Label and features:** label = 1 when `dep_delay` is 15 minutes or more. 12 features: carrier, origin and destination (indexed), distance, and sine/cosine pairs for month, weekday, day of month and scheduled departure time (converted to minutes since midnight, period 1440). Scheduled elapsed time is dropped (0.98 correlation with distance).
4. **Splits:** a random 64/16/20 train, validation and test split, plus a separate time-based hold-out (January to September vs October to December).
5. **Models:** Logistic Regression and Random Forest with class weights (3.85 for delayed rows), and GBT without weights, all in Spark ML Pipelines fitted on the training split. GBT settings are checked with 3-fold cross-validation over 4 settings; it picked the same settings as the untuned model.
6. **Baseline:** the delay rate per origin airport and scheduled hour, learned on the training split only. It answers "does the model beat history?".
7. **Threshold:** the decision threshold with the highest delayed-class F1 on the validation split (0.20), then applied once to the test set.
8. **Checks:** train vs test AUC gap (0.0036 for GBT), feature importance, and a feature-selection test (GBT on 8 ChiSqSelector features drops to AUC-ROC 0.6421).

## Results

AUC-ROC and AUC-PR on the random test split and on the time-based hold-out. A random ranker scores AUC-ROC 0.5, and AUC-PR equal to the delayed share (about 0.206).

| Model | AUC-ROC (random) | AUC-PR (random) | AUC-ROC (later months) | AUC-PR (later months) |
|---|---|---|---|---|
| Origin x hour baseline | 0.6572 | 0.3130 | **0.6278** | **0.2317** |
| Logistic Regression | 0.6531 | 0.3092 | 0.6105 | 0.2148 |
| Random Forest | 0.6709 | 0.3397 | 0.6236 | 0.2290 |
| GBT | **0.7011** | **0.3815** | 0.6268 | 0.2258 |

Accuracy is not used to rank the models: GBT's 0.7969 on the random test split is close to the 0.7940 that always predicting "on time" would score. More tables (threshold sweep, confusion matrices, cross-validation scores) are in [docs/analysis.md](docs/analysis.md).

## Limitations

- **Schedule data only:** weather, air traffic restrictions and late inbound aircraft are not in the features, so ranking power stays modest (AUC-ROC about 0.70).
- **The random split is optimistic:** train and test rows share days and airports. On later months GBT is level with the baseline.
- **Not a like-for-like comparison:** GBT has no class weights while Logistic Regression and Random Forest do, Logistic Regression sees airport indices as ordered numbers, and everything uses one seed (42) with no confidence intervals.
- **Departure delay, not arrival delay:** the US DOT on-time measure is based on arrival, so the results do not map directly to official on-time performance. Impurity importance shows what the trees split on, not causes.

## How to run

Needs Python 3.12 (the CI version) and Java 17 or newer (Spark 4).

```bash
git clone https://github.com/maryam843/flight-departure-delay-prediction-pyspark.git
cd flight-departure-delay-prediction-pyspark
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
```

Lint and tests (the same commands CI runs):

```bash
ruff check src tests
pytest -q
```

Full notebook run (put the CSV in `data/` or set `FLIGHT_DATA_PATH` first; `nbconvert` and `ipykernel` are only needed to run it from the command line):

```bash
pip install nbconvert ipykernel
cd notebooks
jupyter nbconvert --to notebook --execute --output run.ipynb flight_delay_prediction_pyspark.ipynb
```

A full run took about 18.7 minutes on 4 CPU cores with about 8.4 to 8.8 GB of peak memory, and writes the four figures to `figures/`.

## Repo structure

```
├── .github/workflows/ci.yml   # ruff and pytest on push to main and on pull requests
├── data/README.md             # dataset source, columns used, where to put the CSV
├── docs/analysis.md           # full results, threshold table, limitations, EDA figures
├── figures/                   # plots saved by the notebook run
├── notebooks/flight_delay_prediction_pyspark.ipynb
├── src/features.py            # time conversion, cyclic encoding, row-count table
├── tests/test_features.py     # pytest tests for src/features.py
├── pyproject.toml             # pytest and ruff settings
├── requirements.txt           # pinned versions
├── requirements-dev.txt       # adds pytest and ruff
└── LICENSE
```

## Licence and credits

- Code: MIT licence, see [LICENSE](LICENSE).
- Data: "Flight Delay Dataset 2024", Kaggle (hrishitpatil), CC0. Original data: US Bureau of Transportation Statistics, TranStats Airline On-Time Performance, 2024.
