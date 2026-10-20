import math

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.features import add_cyclic, hhmm_to_minutes, row_count_table


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("features-tests")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def test_hhmm_to_minutes(spark):
    df = spark.createDataFrame([(0,), (59,), (100,), (1259,), (1300,), (2359,)], ["hhmm"])
    minutes = [r.m for r in df.select(hhmm_to_minutes(F.col("hhmm")).alias("m")).collect()]
    assert minutes == [0, 59, 60, 779, 780, 1439]


def test_hhmm_hour_boundary_is_one_minute(spark):
    df = spark.createDataFrame([(1259,), (1300,)], ["hhmm"])
    first, second = [r.m for r in df.select(hhmm_to_minutes(F.col("hhmm")).alias("m")).collect()]
    assert second - first == 1


def test_add_cyclic_on_unit_circle(spark):
    df = spark.createDataFrame([(m,) for m in range(1, 13)], ["month"])
    rows = add_cyclic(df, "month", 12).collect()
    assert {"month_sin", "month_cos"} <= set(rows[0].asDict())
    for r in rows:
        assert -1.0 <= r.month_sin <= 1.0
        assert math.isclose(r.month_sin**2 + r.month_cos**2, 1.0, rel_tol=1e-9)


def test_add_cyclic_wraps_at_period(spark):
    df = spark.createDataFrame([(0,), (1439,), (1440,), (720,)], ["minutes"])
    r0, r1439, r1440, r720 = add_cyclic(df, "minutes", 1440, prefix="dep_time").collect()
    assert math.isclose(r0.dep_time_sin, r1440.dep_time_sin, abs_tol=1e-9)
    assert math.isclose(r0.dep_time_cos, r1440.dep_time_cos, abs_tol=1e-9)
    gap_midnight = math.dist((r0.dep_time_sin, r0.dep_time_cos), (r1439.dep_time_sin, r1439.dep_time_cos))
    gap_noon = math.dist((r0.dep_time_sin, r0.dep_time_cos), (r720.dep_time_sin, r720.dep_time_cos))
    assert gap_midnight < 0.01 < gap_noon


def test_row_count_table_percent_removed():
    table = row_count_table([("load", 1000), ("filter", 900), ("sample", 630)])
    assert table["rows"].tolist() == [1000, 900, 630]
    assert table["removed"].tolist() == [0, 100, 270]
    assert table["pct_removed"].tolist() == [0.0, 10.0, 30.0]


def test_row_count_table_keeps_step_order():
    steps = [("b", 5), ("a", 5), ("c", 0)]
    table = row_count_table(steps)
    assert table["step"].tolist() == ["b", "a", "c"]
    assert table["pct_removed"].tolist() == [0.0, 0.0, 100.0]
