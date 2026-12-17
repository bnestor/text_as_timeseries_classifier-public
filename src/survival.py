import numpy as np
import polars as pl
import pandas as pd 

def one_year_survival(df):

    death_df = df.filter(
        pl.col("code").str.contains("MEDS_DEATH")
    )

    if death_df.height == 0:
        return np.array([True])

    death_time = death_df.select(
        pl.col("time").min()
        ).item()
    
    if pd.isna(death_time):
        return np.array([True])
    
    biopsy_time = (
    df.filter(
        pl.col("code").str.contains("PROCEDURE//START//Biopsy")
        )
        .select(
            pl.col("time").min()
            )
            .item()
    )


    survived_one_year = (
        (death_time - biopsy_time).days > 365
    )

    return np.array([survived_one_year])