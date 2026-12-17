import polars as pl
import numpy as np


def extract_mortality_icu(df):
    """
    if the time is less than 48 hours, return nan, elif stay ends with mortality return 1, else return 0
    """

    # get the code col value for the first death or discharge event
    string_label = (
        df.filter(
            (pl.col("code").str.contains("ICU_DISCHARGE//"))
            | (pl.col("code").str.contains("MEDS_DEATH"))
        )
        .group_by(pl.col("code"))
        .first()
        .sort(by="time")
        .select(pl.col("code"))
        .to_series()
        .first()
    )

    # check if the discharge or death event was less than 48 hours
    df = df.filter(
        (pl.col("code").str.contains("ICU_DISCHARGE//"))
        | (pl.col("code").str.contains("ICU_ADMISSION//"))
    ).sort(by="time")
    # print(df.head())
    timing = (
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

    if timing < 48:
        label = np.asarray([np.nan])
    elif string_label.strip() == "MEDS_DEATH":
        label = np.asarray([1.0])
    else:
        label = np.asarray([0.0])

    return label
