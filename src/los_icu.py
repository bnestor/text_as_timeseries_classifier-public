"""
los_icu.py


From Wu et al (2024).  Instruction Tuning Large Language Models to Understand Electronic Health Records:

"Length-of-stay prediction aims to determine whether the patient’s hospital stay will be longer
than 7 days using the first 48 hours of the hospital admission. For both mortality and length-of-stay
prediction tasks, patients with hospital length-of-stay less than 48 hours are filtered."

"""

import polars as pl
import numpy as np


def extract_los_icu(df):
    """
    get ICU length of stay after 24 hours with a 6 hours gap time
    """
    df = df.filter(
        (pl.col("code").str.contains("ICU_DISCHARGE//"))
        | (pl.col("code").str.contains("ICU_ADMISSION//"))
    ).sort(by="time")
    # print(df.head())
    label = (
        df.select(
            pl.col("time")
            .diff()
            .over(pl.col("code").str.split("//").first())
            .dt.total_seconds()
            .alias("time_diff")
        )
        .select(pl.col("time_diff"))
        .to_series()
        .drop_nulls()
        .first()
        / 3600
    )

    # if label is < 30
    if label < 48:
        # gap time, less than 30 hours
        label = np.asarray([np.nan])
    elif label > 24 * 7:
        label = 1
    else:
        label = 0

    return np.asarray([label])
