# Detailed Analysis

Supporting detail for the [project README](../README.md). All numbers come from the saved outputs of [the notebook](../notebooks/flight_delay_prediction_pyspark.ipynb), produced by one run from top to bottom.

## Key insights

- **Departure time is the top feature** by GBT impurity importance (`dep_time_sin` 0.2371), followed by origin airport (0.1703), month (`month_cos` 0.1421), destination airport (0.1156) and carrier (0.0948).
- **Season and weekday:** in the EDA charts, July has the highest average departure delay, and Friday and Sunday the highest by day of week.
- **Carriers differ:** F9 (Frontier) has the highest delay rate in the carrier chart. HA (Hawaiian) and YX have the lowest.
- **Hub airports:** among the 10 busiest origin airports, DFW and CLT have the highest delay rates.
- **Distance barely matters:** the lowest GBT importance (0.0021) and a 0.02 correlation with the label.
- **On later months a simple baseline is level with the model:** trained on January to September and tested on October to December, GBT reaches AUC-ROC 0.6268 and a historical delay rate by origin airport and hour reaches 0.6278.

![GBT feature importance](../figures/gbt_feature_importance.png)

## Approach

- **Pre-departure features only:** schedule, carrier, airports and distance. `dep_delay` is used only to build the label.
- **Cyclical encoding:** month, day of week, day of month and scheduled departure time as sine/cosine pairs. Departure time is converted from HHMM to minutes since midnight first, then encoded with a period of 1440.
- **StringIndexer + Pipelines:** carrier and airports are indexed inside MLlib Pipelines fitted on the training data only.
- **Class weights:** the ratio of on-time to delayed flights is 3.85, so Logistic Regression and Random Forest use a weight of 3.85 on delayed flights. GBT uses no weights.
- **Baseline:** each flight is scored with the training-set delay rate of its origin airport and scheduled hour. Pairs not seen in training get the overall training delay rate.
- **Splits:** a random split into 64% train, 16% validation and 20% test (seed 42), plus a time-based hold-out (train January to September, test October to December).
- **CrossValidator + threshold tuning:** 3-fold CV over GBT depth and iterations on the training split. The decision threshold is then chosen on the validation split, without retraining, and the test set is scored once.

## Main results

Random split, test set of 977,141 flights. F1 is weighted across both classes.

| Model | Accuracy | Weighted F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|
| Logistic Regression | 0.5827 | 0.6225 | 0.6531 | 0.3092 |
| Random Forest | 0.6000 | 0.6383 | 0.6709 | 0.3397 |
| GBT (untuned) | 0.7969 | 0.7306 | 0.7011 | 0.3815 |
| GBT (tuned, CV) | 0.7969 | 0.7306 | 0.7011 | 0.3815 |
| Baseline (origin + hour) | n/a | n/a | 0.6572 | 0.3130 |

The baseline gives a score, not a class, so it has no accuracy or F1.

With the threshold of 0.20 chosen on the validation split, GBT on the test set has precision 0.3135 and recall 0.6713. At the default 0.5 its recall (TP rate) is 0.0775. See [Threshold tuning](#threshold-tuning) below.

![Threshold tuning](../figures/threshold_tuning.png)

The red dashed line in the plot marks the chosen threshold, 0.20, where the delayed-class F1 on the validation split is highest.

## Time-based hold-out

The same pipelines and the baseline are trained on January to September (3,650,810 flights) and tested on October to December (1,237,358 flights).

| Model | Random split AUC-ROC | Random split AUC-PR | Time split AUC-ROC | Time split AUC-PR |
|---|---|---|---|---|
| Logistic Regression | 0.6531 | 0.3092 | 0.6105 | 0.2148 |
| Random Forest | 0.6709 | 0.3397 | 0.6236 | 0.2290 |
| GBT (untuned) | 0.7011 | 0.3815 | 0.6268 | 0.2258 |
| Baseline (origin + hour) | 0.6572 | 0.3130 | 0.6278 | 0.2317 |

- Every model scores lower on later months than on the random split.
- On later months the baseline is level with GBT on AUC-ROC (0.6278 vs 0.6268) and has the highest AUC-PR (0.2317).
- The random split puts flights from the same days and airports in both train and test, so its scores are optimistic for predicting future flights.
- Accuracy is not compared between the two splits, because it depends on the share of delayed flights in each test set.

## Repository structure

```
├── README.md
├── LICENSE
├── requirements.txt          # pinned versions (Java 17 or later is also needed)
├── requirements-dev.txt      # adds pytest and ruff
├── pyproject.toml            # pytest and ruff settings
├── .github/workflows/ci.yml  # ruff and pytest on every push
├── data/README.md            # dataset source and columns used (raw data not included)
├── docs/analysis.md          # results, insights, limitations, next steps, figures
├── figures/                  # plots saved by the notebook run
├── notebooks/flight_delay_prediction_pyspark.ipynb
├── src/features.py           # time conversion, cyclic encoding and row-count helpers
└── tests/test_features.py    # pytest tests for src/features.py
```

## Requirements and run notes

`pip install -r requirements.txt` installs the pinned versions (pyspark 4.0.2, pandas, numpy, matplotlib, seaborn). Spark 4 also needs Java 17 or later.

The configuration cell at the top of the notebook sets the data path, output folder, seed and sample fraction. It reads the CSV from `data/flight_data_2024.csv`, or from the path in the `FLIGHT_DATA_PATH` environment variable. In Google Colab, if that file is missing, it mounts the cloud storage of the signed-in Colab account and looks for `flight_data_2024.csv` at its top level or one folder down. Figures are saved to `figures/`.

The saved outputs come from one run from top to bottom on Spark 4.0.2 (`local[4]`, 16 shuffle partitions, seed 42).

## Data and preprocessing

Source: [Flight Data 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024) (7,079,081 rows x 35 columns). The raw data is not included here. See [data/README.md](../data/README.md) for download and placement.

| Step | Rows |
|---|---|
| Raw file | 7,079,081 |
| Keep 11 columns, remove cancelled flights (`cancelled == 0`) | 6,982,766 |
| Fixed partitioning, 70% random sample (seed 42) | 4,888,168 |
| Drop rows with nulls in `dep_delay`, `distance`, `crs_elapsed_time` | 4,888,168 |
| Train split (64%) | 3,129,022 |
| Validation split (16%) | 782,005 |
| Test split (20%) | 977,141 |

- `cancelled` holds only 0 and 1. The filter removes 96,315 cancelled flights.
- The null drop removes 0 rows.
- Label: 1 if `dep_delay` >= 15 minutes, otherwise 0.
- Only features known before departure are used. `dep_delay` is used only to build the label.
- `crs_elapsed_time` is not used as a feature because it has a 0.98 correlation with `distance`.

## Feature engineering

- **Cyclical encoding.** Month, day of week, day of month and scheduled departure time are circular (December is next to January, 23:59 is next to 00:00). Departure time is converted from HHMM to minutes since midnight before encoding. Each value becomes a sine and a cosine column, giving 8 columns.
- **Categorical columns.** Carrier, origin airport and destination airport are converted to numeric indices with `StringIndexer` (`handleInvalid="keep"` so airports not seen in training do not cause errors).
- **Final feature set.** 12 features: `carrier_idx`, `origin_idx`, `dest_idx`, `distance`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `day_of_month_sin`, `day_of_month_cos`, `dep_time_sin`, `dep_time_cos`.
- **Pipelines.** The indexers, `VectorAssembler` and model are wrapped in MLlib `Pipeline`s, so the indexers are fitted on the training data only.

## Class imbalance

- Delayed: 1,007,765 flights. On time: 3,880,403 flights. Ratio 3.85 : 1. The label mean is 0.2062.
- A model that always predicts "on time" is right for most flights, so accuracy alone is not a useful metric here.
- Logistic Regression and Random Forest were trained with a weight of 3.85 on delayed flights (`weightCol`).
- GBT was trained without class weights. Spark's GBT supports `weightCol`, so adding weights is a possible next step.

## Models

Four models and a baseline were compared on the test set (977,141 flights):

- Logistic Regression (`maxIter=10`, weighted)
- Random Forest (20 trees, `maxDepth=5`, weighted)
- Gradient Boosted Trees (`maxIter=20`, `maxDepth=5`, no weights)
- GBT tuned with 3-fold `CrossValidator` over `maxDepth` in {3, 5} and `maxIter` in {10, 20}
- Baseline: training-set delay rate by origin airport and scheduled hour

How to read the main results table:

- **F1 is weighted across both classes**, so it is pulled up by the large on-time class. The delayed-class numbers below are more informative.
- **AUC-PR is compared with the share of delayed flights** (label mean 0.2062). A random scorer would reach about that value, so GBT's 0.3815 is a real but modest improvement, and the baseline already reaches 0.3130.
- **Tuned and untuned GBT are identical.** The cross-validation grid picked `maxDepth=5`, `maxIter=20` (CV AUC 0.7012), the same settings as the untuned model. CV AUC ranged from 0.6801 to 0.7012 across the 4 settings.

Delayed-class (class 1) metrics at the default 0.5 threshold:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.2820 | 0.6635 | 0.3958 |
| Random Forest | 0.2928 | 0.6652 | 0.4066 |
| GBT | 0.5485 | 0.0775 | 0.1358 |

The weighted models flag many flights and catch about two thirds of delays, but with many false alarms. The unweighted GBT at 0.5 almost never predicts a delay and catches only a small share of them.

## Threshold tuning

GBT ranks flights best on the random split, but the default 0.5 threshold is too high for this imbalanced label. The threshold on GBT's predicted probability was varied on the **validation split** (782,005 flights), without retraining:

| Threshold | Accuracy | Precision | Recall | F1 (delayed) |
|---|---|---|---|---|
| 0.10 | 0.2988 | 0.2238 | 0.9714 | 0.3638 |
| 0.15 | 0.4930 | 0.2677 | 0.8390 | 0.4059 |
| **0.20** | **0.6303** | **0.3149** | **0.6729** | **0.4291** |
| 0.25 | 0.7140 | 0.3627 | 0.5087 | 0.4235 |
| 0.30 | 0.7603 | 0.4091 | 0.3624 | 0.3843 |
| 0.35 | 0.7839 | 0.4581 | 0.2570 | 0.3293 |
| 0.40 | 0.7951 | 0.5115 | 0.1614 | 0.2454 |
| 0.45 | 0.7959 | 0.5284 | 0.1060 | 0.1766 |
| 0.50 | 0.7964 | 0.5491 | 0.0777 | 0.1361 |
| 0.55 | 0.7961 | 0.6090 | 0.0347 | 0.0656 |
| 0.60 | 0.7943 | 0.7229 | 0.0056 | 0.0111 |
| 0.65 | 0.7936 | 0.9375 | 0.0001 | 0.0002 |
| 0.70 to 0.85 | 0.7936 | 0.0000 | 0.0000 | 0.0000 |

The best delayed-class F1 on validation is **0.4291 at threshold 0.20**, so 0.20 is chosen. The test set plays no part in this choice.

The chosen threshold is then applied to the **test set** once: accuracy 0.6295, precision 0.3135, recall 0.6713, F1 0.4274.

Confusion matrix at threshold 0.20 (test set):

| | Predicted on time | Predicted delayed |
|---|---|---|
| Actually on time | 479,972 | 295,908 |
| Actually delayed | 66,158 | 135,103 |

In operational terms, 135,103 real delays get an early flag and 66,158 are missed. The cost is 295,908 false alarms. Whether that trade-off is acceptable depends on what a flag triggers. A cheap action like an internal ops alert can tolerate a low threshold. A passenger-facing notification needs a higher one.

## Overfitting check

| Model | Train AUC | Test AUC | Gap |
|---|---|---|---|
| Logistic Regression | 0.6539 | 0.6531 | 0.0008 |
| Random Forest | 0.6717 | 0.6709 | 0.0007 |
| GBT (untuned) | 0.7048 | 0.7011 | 0.0036 |
| GBT (tuned) | 0.7048 | 0.7011 | 0.0037 |

All train vs test AUC gaps on the random split are at most 0.0037, below the 0.05 rule the notebook uses for overfitting. These gaps compare rows from the same random split. They do not cover later months, where the time-based hold-out gives lower scores.

## Known limitations

- **Schedule features only.** Weather, air traffic control restrictions and the delay of the incoming aircraft are major causes of departure delays, and none of them are in the feature set.
- **No gain over the baseline on later months.** On the time-based hold-out, the origin x hour baseline (AUC-ROC 0.6278) is level with GBT (0.6268).
- **GBT trained without class weights.** Only Logistic Regression and Random Forest use `weightCol`, so the models are not trained the same way.
- **Airports are index-encoded.** `StringIndexer` indices work for tree models, but Logistic Regression treats them as ordered numbers. One-hot encoding would suit it better.
- **One seed.** Sampling, splits and models use seed 42 only, so there is no measure of how much the numbers move with another seed.
- **70% sample.** 30% of the flown flights are not used, to keep the run short.
- **Impurity importance only.** It favours features with many values, such as airports, and does not show cause and effect.
- **ChiSqSelector is not suitable for these features.** ChiSqSelector expects non-negative categorical features, so its ranking of the sine/cosine and continuous features is not reliable. It selected the first 8 features in column order. Retraining GBT on those 8 features lowered AUC from 0.7011 to 0.6421, so all 12 features were kept.
- **Departure delay, not arrival.** The label uses departure delay, so the results do not map directly to on-time measures based on arrival.

## Next steps

- Add weather data for origin and destination airports, and the delay of the inbound aircraft.
- Add congestion features, such as scheduled departures per hour at each airport.
- Train GBT with class weights (`weightCol`) and give Logistic Regression one-hot encoded airports.
- Use a rolling time-based split to choose models and the threshold.
- Repeat the run with several seeds.

## EDA figures

**EDA overview:** departure delay distribution (clipped to -20 to 200 minutes), class distribution and average delay by carrier (1% sample).

![EDA overview](../figures/eda_overview.png)

**EDA extended:** average delay by day of week and by month, delay rate by carrier, distance vs delay, correlation heatmap, and delay rate at the 10 busiest airports.

![EDA extended](../figures/eda_extended.png)
