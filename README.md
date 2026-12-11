# Flight Departure Delay Prediction with PySpark

[![CI](https://github.com/maryam843/flight-departure-delay-prediction-pyspark/actions/workflows/ci.yml/badge.svg)](https://github.com/maryam843/flight-departure-delay-prediction-pyspark/actions/workflows/ci.yml)

Airlines and passengers want early warning of flights that will leave late. This project predicts whether a 2024 US domestic flight will leave 15 or more minutes late, using only schedule information known before departure, built in PySpark on 4.9 million flights.

## Key results

- **On a random test split the model beats history:** Gradient Boosted Trees (GBT) reach AUC-ROC 0.7011, against 0.6572 for a baseline that uses each airport's past delay rate by hour.
- **On later months it does not:** trained on January to September and tested on October to December, GBT and the baseline are level (0.6268 vs 0.6278).
- **As an alert,** a 0.20 threshold catches about two thirds of delayed flights, at the cost of many false alarms.

**Tools:** Python, PySpark, Spark MLlib, pandas, NumPy, Matplotlib, seaborn, Jupyter, pytest, GitHub Actions

## Data

- **Source:** [Flight Delay Dataset 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024), built from US Bureau of Transportation Statistics on-time data. Licence CC0.
- **Not in the repo** because of its size (about 1.3 GB). Download the full file as `data/flight_data_2024.csv`, see [data/README.md](data/README.md).

## Approach

1. Kept schedule fields known before departure, dropped cancelled flights and took a fixed 70% sample.
2. Labelled flights 15 or more minutes late, and encoded month, weekday and departure time as cycles.
3. Trained Logistic Regression, Random Forest and GBT in Spark ML Pipelines, and compared them with the airport-and-hour history baseline.
4. Tested twice: on a random split and on later months.
5. Chose the alert threshold on the validation split only. Full tables are in [docs/analysis.md](docs/analysis.md).

## Limitations

- Schedule data only: weather, air traffic and late inbound aircraft are not included, so ranking power stays modest.
- The random split is optimistic, because train and test flights share days and airports.
- Departure delay, not arrival delay, so the results do not match official on-time figures.

## How to run

Python 3.12 and Java 17 or newer (Spark 4):

```bash
git clone https://github.com/maryam843/flight-departure-delay-prediction-pyspark.git
cd flight-departure-delay-prediction-pyspark
pip install -r requirements-dev.txt
ruff check src tests && pytest -q
```

To rerun the study, put the CSV in `data/` (or set `FLIGHT_DATA_PATH`) and run `notebooks/flight_delay_prediction_pyspark.ipynb` (about 19 minutes on 4 cores).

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
