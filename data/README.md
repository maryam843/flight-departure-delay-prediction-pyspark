# Data

The raw data is not included in this repository. Download it from Kaggle:

https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024

- File: `flight_data_2024.csv` (the full file, not the sample file)
- Size: 7,079,081 rows x 35 columns, about 1.3 GB
- Scope: US domestic flights in 2024

## Columns used

The notebook reads all 35 columns and then keeps these 11:

| Column | Use |
|---|---|
| `month` | feature (sine/cosine encoded) |
| `day_of_week` | feature (sine/cosine encoded) |
| `day_of_month` | feature (sine/cosine encoded) |
| `crs_dep_time` | feature: scheduled departure time, converted from HHMM to minutes since midnight, then sine/cosine encoded |
| `op_unique_carrier` | feature: carrier code (StringIndexer) |
| `origin` | feature: origin airport (StringIndexer) |
| `dest` | feature: destination airport (StringIndexer) |
| `distance` | feature |
| `crs_elapsed_time` | used in EDA only, dropped as a feature (0.98 correlation with distance) |
| `dep_delay` | target source: label is 1 when `dep_delay` >= 15 minutes |
| `cancelled` | filter: only rows with `cancelled == 0` are kept |

## Where to put it

The configuration cell at the top of the notebook looks for the CSV in this order:

1. The path in the `FLIGHT_DATA_PATH` environment variable, if it is set.
2. `data/flight_data_2024.csv` in the repository. In Google Colab the notebook clones
   the repository first, so this is the `data/` folder of that clone.
3. In Google Colab only, if that file is missing: the notebook mounts the cloud storage of the
   signed-in Colab account and looks for `flight_data_2024.csv` at its top level or one folder down.

Plots are saved to the `figures/` folder of the repository.

The whole `data/` folder except this README is listed in `.gitignore`, so a local
copy placed here will not be committed.

## Licence and credit

The Kaggle dataset is published under CC0 (public domain). It is built from the
US Bureau of Transportation Statistics (BTS) TranStats Airline On-Time Performance
data for 2024.
