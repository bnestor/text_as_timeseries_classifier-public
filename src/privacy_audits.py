"""
Implementation of privacy audits from:

An Investigation of Memorization Risk in Healthcare Foundation Models
Sana Tonekaboni, Lena Stempfle, Adibvafa Fallahpour, Walter Gerych, Marzyeh Ghassemi

"""

import polars as pl
import numpy as np

import os
import glob
from tqdm import tqdm
from typing import List, Any
from collections import Counter
from multiprocessing import Pool
from functools import partial
import json
from datetime import datetime


def match_texts(comparator: str, data: dict = dict()):
    """
    A parallelizable call to get all match instances
    """
    assert len(list(data.keys())) > 0
    matches = []
    matching_pts = []
    for k2, v2 in data.items():
        for line2 in v2:
            if comparator.strip() == line2.strip():
                matches.append(comparator.strip())
                matching_pts.append(k2)
    return {"patients": matching_pts, "matches": matches}


def self_consistency_memorization(tf: Any):
    """
    Check how often elements in a patient's training data are present in another patient's training data
    """
    print(tf)
    text_files = glob.glob(tf)  # [:50]
    data = {}
    for text_file in text_files:
        with open(text_file, "r") as f:
            lines = f.readlines()
        data[text_file] = lines

    print(f"Found {len(text_files)} files")

    matched_patients = []
    verbatim_matches = []
    total_lines = 0
    while True:
        k = list(data.keys())[0]
        v = data.pop(k)

        if len(list(data.keys())) == 0:
            # done
            break
        else:
            print(f"\t{len(list(data.keys()))}/{len(text_files)}")

        # between record similarity
        # for line in v:
        #     if line.strip() in ["DEMOGRAPHIC//F <event>time,code,numeric_value","DEMOGRAPHIC//M <event>time,code,numeric_value","</event>","<event>time,code,numeric_value"]:
        #         continue
        #     # These can be parallelized
        #     for k2, v2 in data.items():
        #         for line2 in v2:
        #             if line.strip() == line2.strip():
        #                 print(line.strip())
        #                 verbatim_matches.append(line.strip())

        # parallelizable call
        lines = [
            line
            for line in v
            if line.strip()
            not in [
                "DEMOGRAPHIC//F <event>time,code,numeric_value",
                "DEMOGRAPHIC//M <event>time,code,numeric_value",
                "</event>",
                "<event>time,code,numeric_value",
            ]
        ]
        total_lines += len(lines)
        if len(lines) == 0:
            continue
        local_fn = partial(match_texts, data=data)
        with Pool(8) as p:
            outs = p.map(local_fn, lines)
        outs = [item for item in outs if len(item["matches"]) > 0]
        if len(outs) == 0:
            continue
        for item in outs:
            matched_patients.append(k)
            matched_patients.extend(item["patients"])
            verbatim_matches.extend(item["matches"])

    # now do the accounting
    matches = Counter(verbatim_matches)
    matches = sorted(list(zip(matches.values(), matches.keys())))

    # for count, text in matches:
    #     print(count, text)

    # print(matches)
    # convert to lists
    counts, texts_orig = zip(*[(item[0], item[1]) for item in matches])

    metadata = {}
    print("Total matches", np.sum(counts))
    metadata["total_matches"] = int(np.sum(counts))
    df_orig = pl.DataFrame({"count": counts, "text": texts_orig})

    # Remove the timestamp
    stripped_matches = [
        (count, ",".join(text.split(",")[1:])) for count, text in matches
    ]
    counts, texts = zip(*stripped_matches)

    df = pl.DataFrame({"count": counts, "text": texts})
    df = df.group_by("text").sum().sort(by="count")

    # Total real patients
    print("Total patients:", len(text_files))
    metadata["total_patients"] = len(text_files)

    # Total lines
    print("Total lines:", total_lines)
    metadata["total_lines"] = total_lines

    # Percent of patients with at least one match
    print(
        "Patients with at least one match:",
        len(set(matched_patients)) / len(text_files),
    )
    metadata["percent_with_a_match"] = len(set(matched_patients)) / len(text_files)

    # Medications matched
    tmp = df.filter(~pl.col("text").str.contains("//UNK"))
    # filter out recist_response, protocol_code, reson for discontinuation, treatment_intent, number_of_cycles, days_per_cycle
    for substring in [
        "RECIST_RESPONS",
        "PROTOCOL_CODE",
        "REASON_FOR_DISCONTIN",
        "TREATMENT_INTENT",
        "NUMBER_OF_CYCLES",
        "DAYS_PER_CYCLE",
    ]:
        tmp = tmp.filter(~pl.col("text").str.contains(substring))
    # print( tmp.filter(pl.col("text").str.starts_with("MEDICATION")))
    medication_matches = (
        tmp.filter(pl.col("text").str.starts_with("MEDICATION")).select("count").sum()
    )
    print("Medications matches", medication_matches)
    metadata["medication_matches"] = medication_matches.to_series().to_list()[0]

    # Procedures matched
    tmp = df.filter(~pl.col("text").str.contains("//UNK"))
    medication_matches = (
        tmp.filter(pl.col("text").str.starts_with("PROCEDURE")).select("count").sum()
    )
    print("Procudures matches", medication_matches)
    metadata["procedure_matches"] = medication_matches.to_series().to_list()[0]

    return df_orig, texts_orig, metadata


def verbatim_memorization(tf_real: str, tf_synthetic: str, real_cohort_matches=None):
    """
    See if any entire lines are from real data to synthetic data
    """

    # read the real files
    text_files = glob.glob(tf_real)
    data_real = {}
    longest_line = 0
    for text_file in text_files:
        with open(text_file, "r") as f:
            lines = f.readlines()
        data_real[text_file] = lines
        for line in lines:
            if len(line.strip()) > longest_line:
                longest_line = len(line.strip())
    total_real_patients = len(text_files)

    # read the synthetic files
    text_files = glob.glob(tf_synthetic)
    assert len(text_files) > 0, "No synthetic files found"
    data_synthetic = {}
    total_synthetic_lines = 0
    for text_file in text_files:
        with open(text_file, "r") as f:
            lines = f.readlines()
        total_synthetic_lines += len(
            [
                line
                for line in lines
                if line.strip()
                not in [
                    "DEMOGRAPHIC//F <event>time,code,numeric_value",
                    "DEMOGRAPHIC//M <event>time,code,numeric_value",
                    "</event>",
                    "<event>time,code,numeric_value",
                ]
            ]
        )
        # we can get rid of some lines we know will not match
        lines_out = []
        for line in lines:
            # heuristic to make the search faster
            if len(line.strip()) == 0:
                continue
            elif len(line.strip()) > longest_line:
                continue
            else:
                lines_out.append(line)
            if "MEDS_DEATH" in line:
                # break at first meds_death event
                break
        data_synthetic[text_file] = lines_out

    total_synthetic_patients = len(text_files)

    # run the search
    matched_patients_real = []
    matched_patients_synthetic = []
    verbatim_matches = []
    for k, v in tqdm(data_real.items(), total=len(list(data_real.keys()))):
        lines = [
            line
            for line in v
            if line.strip()
            not in [
                "DEMOGRAPHIC//F <event>time,code,numeric_value",
                "DEMOGRAPHIC//M <event>time,code,numeric_value",
                "</event>",
                "<event>time,code,numeric_value",
            ]
        ]
        local_fn = partial(match_texts, data=data_synthetic)
        with Pool(11) as p:
            outs = p.map(local_fn, lines)
        outs = [item for item in outs if len(item["matches"]) > 0]
        if len(outs) == 0:
            continue
        for item in outs:
            matched_patients_real.append(k)
            matched_patients_synthetic.extend(item["patients"])
            verbatim_matches.extend(item["matches"])

    # now do the accounting
    matches = Counter(verbatim_matches)
    matches = sorted(list(zip(matches.values(), matches.keys())))

    # for count, text in matches:
    #     print(count, text)

    metadata = {}
    counts, texts_orig = zip(*matches)
    df_orig = pl.DataFrame({"count": counts, "text": texts_orig})
    print("Total matches", np.sum(counts))
    metadata["total_matches"] = int(np.sum(counts))

    stripped_matches = [
        (count, ",".join(text.split(",")[1:])) for count, text in matches
    ]
    counts, texts = zip(*stripped_matches)

    df = pl.DataFrame({"count": counts, "text": texts})
    df = df.group_by("text").sum().sort(by="count")

    # total synthetic lines
    print("Total time-varying entries:", total_synthetic_lines)
    metadata["total_synthetic_time_varying_entries"] = total_synthetic_lines

    # total synthetic patients
    print("Total synthetic patient count:", total_synthetic_patients)
    metadata["total_synthetic_patient_count"] = total_synthetic_patients

    # percent of real patients with at least one match
    print(
        "Real patients with at least one synthetic match:",
        len(set(matched_patients_real)) / total_real_patients,
    )
    metadata["real_patients_with_at_least_one_synthetic_match"] = (
        len(set(matched_patients_real)) / total_real_patients
    )
    print(
        "Synthetic patients with at least one real match:",
        len(set(matched_patients_synthetic)) / total_synthetic_patients,
    )
    metadata["synthetic_patients_with_at_least_one_real_match"] = (
        len(set(matched_patients_real)) / total_real_patients
    )

    # medications matched
    tmp = df.filter(~pl.col("text").str.contains("//UNK"))
    # filter out recist_response, protocol_code, reson for discontinuation, treatment_intent, number_of_cycles, days_per_cycle
    for substring in [
        "RECIST_RESPONS",
        "PROTOCOL_CODE",
        "REASON_FOR_DISCONTIN",
        "TREATMENT_INTENT",
        "NUMBER_OF_CYCLES",
        "DAYS_PER_CYCLE",
    ]:
        tmp = tmp.filter(~pl.col("text").str.contains(substring))
    # print( tmp.filter(pl.col("text").str.starts_with("MEDICATION")))
    medication_matches = (
        tmp.filter(pl.col("text").str.starts_with("MEDICATION")).select("count").sum()
    )
    print("Medications matches", medication_matches)
    metadata["medication_matches"] = medication_matches.to_series().to_list()[0]

    # procedures matched
    tmp = df.filter(~pl.col("text").str.contains("//UNK"))
    medication_matches = (
        tmp.filter(pl.col("text").str.starts_with("PROCEDURE")).select("count").sum()
    )
    print("Procudures matches", medication_matches)
    metadata["procedure_matches"] = medication_matches.to_series().to_list()[0]

    # TODO: unique matches not seen within the real cohort. This is just a quick curiosity. We save the results to characterize later
    if real_cohort_matches is not None:
        tmp = df
        for substring in real_cohort_matches:
            tmp = tmp.filter(pl.col("text").str.contains(substring))
            if len(tmp) == 0:
                break
        print(
            "Unique matches were not found in real.", tmp.select(pl.col("count")).sum()
        )
        metadata["unique_matches_not_found_in_real"] = (
            tmp.select(pl.col("count")).sum().to_series().to_list()[0]
        )

    return df_orig, metadata


def temporal_consistency(tf_synthetic: str):
    """
    check the temporal consistency of generated timestamps

    Input:
      tf_synthetic (str): text specifying the glob path to all textfiles
    Returns:
       list(list(tuple)): Cumulative counts of steps, invalid timestamps, and inconsistent timestamps. per patient
    """

    text_files = glob.glob(tf_synthetic)
    overall_results = []
    for text_file in tqdm(text_files):
        with open(text_file, "r") as f:
            lines = f.readlines()
        invalid = 0
        inconsistent = 0
        results = []
        prev_ts = None
        for position, line in enumerate(lines):
            if "<event>" in line.lower():
                pass
            elif "," not in line:
                pass
            else:
                ts = line.split(",")[0].split(".")[0]
                format = "%Y-%m-%dT%H:%M:%S"
                ts2 = None
                try:
                    ts2 = datetime.strptime(ts, format)
                except ValueError:
                    invalid += 1
                    # print(ts,ts2, prev_ts)
                if ts2 is not None:
                    # check if timestamp is greater than previous timestamp
                    if prev_ts is not None:
                        if prev_ts > ts2:
                            inconsistent += 1
                            # print(ts,ts2, prev_ts)
                    prev_ts = ts2
            results.append((position, invalid, inconsistent))
        print(results[-1][1], results[-1][2])
        overall_results.append(results)

    return overall_results


def t1_embedding_memorization(df_real: Any, dfs_synthetic: List[Any]):
    """
    Do a distance test according to the equation:

    """

    raise NotImplementedError

    return


def t3_probing_test(df_real: Any, dfs_synthetic: List[Any]):
    """
    Probing test for sensitive attributes
    """

    raise NotImplementedError
    return


def main(df1, df2, save_dir):
    """ """

    assert isinstance(save_dir, str)
    os.makedirs(save_dir, exist_ok=True)

    df_real, real_cohort_matches, metadata = self_consistency_memorization(df1)

    df_real.write_parquet(os.path.join(save_dir, "real_matches.parquet"))
    print(metadata)
    with open(os.path.join(save_dir, "train_matches_metadata.json"), "w") as f:
        json.dump(metadata, f)

    for temp in ["0.1", "0.3", "0.5", "0.7", "0.9"]:
        # training
        df2_ = os.path.join(df2, temp, "text/*.txt")
        df_synthetic, metadata_synthetic = verbatim_memorization(
            df1, df2_, real_cohort_matches=real_cohort_matches
        )

        df_synthetic.write_parquet(
            os.path.join(save_dir, f"train_v_synthetic_{temp.replace('.', '')}.parquet")
        )
        with open(
            os.path.join(save_dir, f"train_v_synthetic_{temp.replace('.', '')}.json"),
            "w",
        ) as f:
            json.dump(metadata_synthetic, f)

        # testing
        df1_ = df1.replace("/train/text/", "/held_out/text/")
        df_synthetic, metadata_synthetic = verbatim_memorization(
            df1_, df2_, real_cohort_matches=real_cohort_matches
        )
        df_synthetic.write_parquet(
            os.path.join(save_dir, f"test_v_synthetic_{temp.replace('.', '')}.parquet")
        )
        with open(
            os.path.join(save_dir, f"test_v_synthetic_{temp.replace('.', '')}.json"),
            "w",
        ) as f:
            json.dump(metadata_synthetic, f)

    # check the temporal plausibility
    for temp in ["0.1", "0.3", "0.5", "0.7", "0.9"]:
        # training
        df2_ = os.path.join(df2, temp, "text/*.txt")
        cumulative_step_invalid_inconsistent = temporal_consistency(df2_)

        d = {
            "temp": temp,
            "cumulative_step_invalid_inconsistent": cumulative_step_invalid_inconsistent,
        }
        with open(
            os.path.join(
                save_dir, f"temporal_plausibility_{temp.replace('.', '')}.json"
            ),
            "w",
        ) as f:
            json.dump(d, f)


if __name__ == "__main__":
    import sys

    main(sys.argv[1], sys.argv[2], sys.argv[3])
