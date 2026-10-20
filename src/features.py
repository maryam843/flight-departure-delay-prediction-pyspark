"""Feature helpers used by the flight delay notebook."""

import math

import pandas as pd
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F


def hhmm_to_minutes(hhmm: Column) -> Column:
    """Convert an HHMM clock value (for example 1305) to minutes since midnight (785)."""
    return F.floor(hhmm / 100) * 60 + hhmm % 100


def add_cyclic(df: DataFrame, input_col: str, period: float, prefix: str | None = None) -> DataFrame:
    """Add <prefix>_sin and <prefix>_cos columns for a value that repeats every `period` units."""
    prefix = prefix or input_col
    angle = F.col(input_col) * (2 * math.pi / period)
    return df.withColumn(f"{prefix}_sin", F.sin(angle)).withColumn(f"{prefix}_cos", F.cos(angle))


def row_count_table(steps: list[tuple[str, int]]) -> pd.DataFrame:
    """Rows left after each step, with rows and percent removed relative to the previous step."""
    records = []
    previous = None
    for step, rows in steps:
        removed = 0 if previous is None else previous - rows
        pct_removed = 0.0 if not previous else round(100.0 * removed / previous, 2)
        records.append({"step": step, "rows": rows, "removed": removed, "pct_removed": pct_removed})
        previous = rows
    return pd.DataFrame(records)
