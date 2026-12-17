"""
readmission.py
"""

import polars as pl
import numpy as np
from datetime import datetime


def extract_readmission_icu(df):
    """
    get 14 day readmission label
    """
    df = df.filter(
        (pl.col("code").str.contains("HOSPITAL_DISCHARGE//"))
        | (pl.col("code").str.contains("HOSPITAL_ADMISSION//"))
    ).sort(by="time")

    # add an extra row far in the future so that folks who are not readmitted do not get marked as None.
    df = pl.concat(
        [
            df,
            pl.DataFrame(
                {
                    "time": datetime(year=2500, month=1, day=1),
                    "code": "HOSPITAL_ADMISSION//dummy",
                    "numeric_value": None,
                }
            ),
        ]
    )

    # filter rows before HOSPITAL_DISCHARGE//DIED
    try:
        death_discharge_idx = df.select(
            pl.arg_where(pl.col("code").str.contains("HOSPITAL_DISCHARGE//DIED"))
        ).item()
        if death_discharge_idx == 0:
            return np.asarray([np.nan])
        df = df.slice(0, death_discharge_idx)
    except ValueError:
        # no death
        pass
    label = (
        df.with_columns(
            pl.col("time")
            .diff()
            .over(pl.col("code").str.split("//").first())
            .dt.total_seconds()
            .alias("time_diff")
        )
        .filter(pl.col("code").str.contains("HOSPITAL_ADMISSION//"))
        .select(pl.col("time_diff"))
        .to_series()
        .drop_nulls()
        .first()
    )

    if label is None:
        label = np.asarray([np.nan])
    else:
        label = label / 3600 / 24
        if label <= 14:
            label = 1
        else:
            label = 0

    return np.asarray([label])

