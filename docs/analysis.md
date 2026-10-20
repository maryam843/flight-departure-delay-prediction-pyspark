# Detailed Analysis

Supporting detail for the [project README](../README.md). All numbers come from the saved outputs of [the notebook](../notebooks/flight_delay_prediction_pyspark.ipynb).

## Key insights

- **Departure time is the top feature** (GBT importance about 0.24). Delays build up over the day as earlier late arrivals push back later departures.
- **July and Friday peaks:** July has the highest average delay (about 22 minutes) and Friday the highest by day of week (about 14 to 15 minutes).
- **Carriers differ:** F9 (Frontier) has the highest delay rate at about 28%. HA (Hawaiian) and YX have the lowest.
- **Hub airports:** among the 10 busiest airports, DFW (about 27%) and CLT (about 26%) have the highest delay rates.
- **Distance barely matters:** near-zero GBT importance and a 0.02 correlation with the label.

![GBT feature importance](../figures/gbt_feature_importance.png)

## Approach

- **Pre-departure features only:** schedule, carrier, airports and distance. `dep_delay` is used only to build the label.
- **Cyclical encoding:** month, day of week, day of month and departure time as sine/cosine pairs.
- **StringIndexer + Pipelines:** carrier and airports indexed inside MLlib Pipelines fitted on training data only.
- **Class weights:** 20.6% of flights are delayed (3.85 : 1), so LR and RF use a weight of 3.85 on delayed flights.
- **CrossValidator + threshold tuning:** 3-fold CV over GBT depth and iterations, then the decision threshold is tuned without retraining.

## Main results

Test set of 977,141 flights. F1 is weighted across both classes.

| Model | Accuracy | Weighted F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|
| Logistic Regression | 0.5827 | 0.6225 | 0.6531 | 0.3092 |
| Random Forest | 0.6000 | 0.6383 | 0.6709 | 0.3397 |
| GBT (untuned) | 0.7969 | 0.7306 | 0.7011 | 0.3815 |
| GBT (tuned, CV) | 0.7969 | 0.7306 | 0.7011 | 0.3815 |

Lowering the GBT threshold to 0.20 catches 67.1% of delays instead of 7.8%. The full threshold table is in [Threshold tuning](#threshold-tuning) below.

![Threshold tuning](../figures/threshold_tuning.png)

The red line in the plot marks 0.35, which the plot code labels "Suggested threshold". The threshold chosen in the analysis is 0.20, where delayed-class F1 is highest.

## Repository structure

```
├── README.md
├── requirements.txt
├── data/README.md          # dataset source and columns used (raw data not included)
├── docs/analysis.md        # results, insights, limitations, next steps, figures
├── figures/                # plots saved from the notebook
└── notebooks/flight_delay_prediction_pyspark.ipynb
```

## Requirements and run notes

`pip install -r requirements.txt` (pyspark, pandas, numpy, matplotlib, seaborn). Outside Colab you also need Java 17 or later, and you need to replace the Google Drive path.

The saved outputs come from a run on Spark 4.0.2. Cells were not run strictly in order, so a fresh run may differ slightly.

## Data and preprocessing

Source: [Flight Data 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024) (7,079,081 rows x 35 columns). The raw data is not included here. See [data/README.md](../data/README.md) for download and placement.

| Step | Rows |
|---|---|
| Raw file | 7,079,081 |
| Keep 11 columns, remove cancelled flights (`cancelled == 0`) | 6,982,766 |
| 70% random sample (seed 42), drop rows with nulls in `dep_delay`, `distance`, `crs_elapsed_time` | 4,888,168 |
| Train split (80%, seed 42) | 3,129,022 |
| Test split (20%) | 977,141 |

- Label: 1 if `dep_delay` >= 15 minutes, otherwise 0.
- Only features known before departure are used. `dep_delay` is used only to build the label.
- `crs_elapsed_time` was dropped as a feature because it has a 0.98 correlation with `distance`.

## Feature engineering

- **Cyclical encoding.** Month, day of week, day of month and scheduled departure time are circular (December is next to January, 23:59 is next to 00:00). Each one is turned into a sine and a cosine column, giving 8 columns.
- **Categorical columns.** Carrier, origin airport and destination airport are converted to numeric indices with `StringIndexer` (`handleInvalid="keep"` so unseen airports in the test set do not cause errors).
- **Final feature set.** 12 features: `carrier_idx`, `origin_idx`, `dest_idx`, `distance`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `day_of_month_sin`, `day_of_month_cos`, `dep_time_sin`, `dep_time_cos`.
- **Pipelines.** The indexers, `VectorAssembler` and model are wrapped in MLlib `Pipeline`s, so the indexers are fitted on the training data only.

## Class imbalance

- Delayed: 1,007,765 flights (20.6%). On time: 3,880,403 flights (79.4%). Ratio 3.85 : 1.
- A model that always predicts "on time" would get about 79% accuracy, so accuracy alone is not a useful metric here.
- Logistic Regression and Random Forest were trained with a weight of 3.85 on delayed flights (`weightCol`).
- GBT was trained without class weights. Spark 3.0+ supports `weightCol` for GBT, so adding weights is a planned improvement.

## Models

Four models were compared on the test set (977,141 flights):

- Logistic Regression (`maxIter=10`, weighted)
- Random Forest (20 trees, `maxDepth=5`, weighted)
- Gradient Boosted Trees (`maxIter=20`, `maxDepth=5`, no weights)
- GBT tuned with 3-fold `CrossValidator` over `maxDepth` in {3, 5} and `maxIter` in {10, 20}

How to read the main results table in the README:

- **F1 is weighted across both classes**, so it is pulled up by the large on-time class. The delayed-class numbers below are more informative.
- **AUC-PR baseline is about 0.21**, the share of delayed flights. A random model would score about 0.21, so GBT's 0.3815 is a real improvement, but a modest one.
- **Tuned and untuned GBT are identical.** Cross-validation picked `maxDepth=5`, `maxIter=20` (CV AUC 0.7012), which were already the untuned settings. CV AUC ranged from 0.6801 to 0.7012 across the 4 settings.

Delayed-class (class 1) metrics at the default 0.5 threshold:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.2820 | 0.6635 | 0.3958 |
| Random Forest | 0.2928 | 0.6652 | 0.4066 |
| GBT | 0.5485 | 0.0775 | 0.1358 |

The weighted models flag many flights and catch about two thirds of delays, but with many false alarms. The unweighted GBT at 0.5 almost never predicts a delay and catches only 7.8% of them.

## Threshold tuning

GBT ranks flights best (highest AUC-ROC and AUC-PR), but the default 0.5 threshold is too high for a 20.6% positive class. The threshold on GBT's predicted probability was varied without retraining:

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

The best delayed-class F1 is **0.4291 at threshold 0.20**, with recall 0.673 and precision 0.315. At the default 0.50, recall is only 0.078. Lowering the threshold raises recall about tenfold without retraining.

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

All train vs test AUC gaps are under 0.01, so none of the models is overfitting. The limit on performance comes from the features available, not from model variance.

## Known limitations

- **Cancelled-flight filter.** Filtering to `cancelled == 0` removed 1.4% of rows (7,079,081 to 6,982,766). That is far above typical cancellation rates. It may also be dropping rows where `cancelled` is null. This needs to be checked.
- **Null drop.** Sampling 70% of 6,982,766 rows and then dropping nulls left 4,888,168 rows, so the null drop removed about half of the sample. The removed rows may not be random.
- **Threshold chosen on the test set.** The 0.20 threshold was picked using test data, so the threshold-tuned metrics are somewhat optimistic. A separate validation set should be used.
- **GBT trained without class weights.** Only LR and RF used `weightCol`.
- **Airports are index-encoded.** `StringIndexer` indices work for tree models, but Logistic Regression treats them as ordered numbers, which is not ideal. One-hot encoding would suit LR better.
- **ChiSqSelector is not suitable for these features.** ChiSqSelector expects non-negative categorical features, so its ranking of the sine/cosine and continuous features is not reliable. It selected the first 8 features in column order. Retraining GBT on those 8 features lowered AUC from 0.7011 to 0.6421, so all 12 features were kept.
- **No weather or air traffic data.** Weather, air traffic control restrictions and the delay of the incoming aircraft are major causes of departure delays, and none of them are in the feature set.

## Next steps

- Add weather data for origin and destination airports.
- Add airport congestion features, such as scheduled departures per hour and historical delay rates by airport and hour.
- Train GBT with class weights (`weightCol`).
- Choose the decision threshold on a validation split, then report final metrics on an untouched test set.
- Check the cancelled filter and the null drop to recover rows that should not have been removed.

## EDA figures

**EDA overview:** departure delay distribution (clipped to -20 to 200 minutes), class distribution and average delay by carrier (1% sample).

![EDA overview](../figures/eda_overview.png)

**EDA extended:** average delay by day of week and by month, delay rate by carrier, distance vs delay, correlation heatmap, and delay rate at the 10 busiest airports.

![EDA extended](../figures/eda_extended.png)
