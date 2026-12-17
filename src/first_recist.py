import numpy as np
import polars as pl


def extract_first_recist(df):
    recist_rows = df.filter(pl.col("code").str.contains("RECIST_RESPONS")).sort("time")

    if recist_rows.height == 0:
        return None

    recist_rows = recist_rows.with_columns(
        pl.col("code").str.split("//").list.last().str.strip_chars().alias("code")
    )

    replacements = {
        "PARTIAL RESPONSE": "PR",
        "PHYSICIAN ASSESSED PR": "PR",
        "PHYSICIAN ASSESSED CR": "CR",
        "PHYSICIAN ASSESSED PD": "PD",
        "PHYSICIAN ASSESSED SD": "SD",
        "COMPLETE RESPONSE": "CR",
        "STABLE DISEASE": "SD",
        "PROGRESSIVE DISEASE": "PD",
        "MINOR PARTIAL RESPONSE": "PR",
        "MIXED": "SD",
    }

    for k, v in replacements.items():
        recist_rows = recist_rows.with_columns(
            pl.col("code").str.to_uppercase().replace(k, v).alias("code")
        )

    if recist_rows.height == 0:
        return None

    # get the first element of the recist response
    first_recist = recist_rows.select("code").to_series()[0]

    if len(first_recist) == 0:
        return None

    # get the value from the code column
    try:
        response = first_recist.split()[-1]
    except Exception as e:
        print(e)
        print("**" * 50)
        raise

    if "UNK" in response:
        return None

    elif response in ["PR", "CR"]:
        return np.array([True])

    elif response in ["SD", "PD"]:
        return np.array([False])

    return None
