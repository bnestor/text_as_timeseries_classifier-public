"""
visualise_results.py
"""

import polars as pl
import json

import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
from matplotlib.ticker import MaxNLocator

import numpy as np
import sklearn.metrics
import os
import scipy.stats
import statsmodels.stats.multitest
from collections import defaultdict
from copy import deepcopy
import torch
from datetime import datetime
import glob
from omegaconf import OmegaConf

from utils import roc_analysis_from_gaussian_samplestats
from LiRA import evaluate_attack
from attack_util import logit_score


def loo_auroc(labels, logits):
    """
    Get variability through LOO sampling
    """
    labels = np.asarray(labels).astype(float)
    logits = np.asarray(logits)
    aurocs = []
    for i in range(len(labels)):
        loo_labels = deepcopy(labels)
        loo_labels[i] = np.nan
        loo_logits = deepcopy(logits)
        loo_logits = loo_logits[np.where(~np.isnan(loo_labels))]
        loo_labels = loo_labels[np.where(~np.isnan(loo_labels))]
        aurocs.append(sklearn.metrics.roc_auc_score(loo_labels, loo_logits))

    # print(np.std(aurocs))
    return np.mean(aurocs), np.std(aurocs), np.std(aurocs) / np.sqrt(len(labels))


def experiment_checklist(root_dir):
    """
        Create a checklist of experiments to run
    data/
    data/recist_results
    data/recist_results/real
    data/recist_results/real_epsilon_8
    data/recist_results/synthetic_t0.9
    ...
    """
    tasks = ["nlines_results", "recist_results", "median_survival_results"]

    # jobs to complete
    jobs_to_complete = []
    # hyperparameter tuning real
    for task in tasks:
        if not (
            os.path.exists(
                os.path.join(root_dir, task, "real", "trial_49", "best_model.pt")
            )
        ):
            jobs_to_complete.append("hyperparameter tuning real " + task)

    # hyperparameter tuning epsilons
    for task in tasks:
        for epsilon in [1, 8, 100]:
            epsilon_string = f"epsilon_{epsilon}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, epsilon_string, "trial_49", "best_model.pt"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"hyperparameter tuning epsilon {epsilon_string} {task}"
                )

    # hyperparameter tuning synthetic
    for task in tasks:
        for temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            temp_string = f"synthetic_t{str(temp)}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, temp_string, "trial_49", "best_model.pt"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"hyperparameter tuning synthetic {temp_string} {task}"
                )

    jobs_to_complete.append("==" * 50)
    # train_best
    for task in tasks:
        if not (
            os.path.exists(
                os.path.join(root_dir, task, "real", "best_model", "best_model.pt")
            )
        ):
            jobs_to_complete.append("train best_model real " + task)
    for task in tasks:
        for epsilon in [1, 8, 100, 300]:
            epsilon_string = f"epsilon_{epsilon}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, epsilon_string, "best_model", "best_model.pt"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"train best_model epsilon {epsilon_string} {task}"
                )
    for task in tasks:
        for temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            temp_string = f"synthetic_t{str(temp)}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, temp_string, "best_model", "best_model.pt"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"train best_model synthetic {temp_string} {task}"
                )

    # test best
    jobs_to_complete.append("==" * 50)
    # train_best
    for task in tasks:
        if not (
            os.path.exists(
                os.path.join(root_dir, task, "real", "best_model", "results.csv")
            )
        ):
            jobs_to_complete.append("test best_model real " + task)
    for task in tasks:
        for epsilon in [1, 8, 100, 300]:
            epsilon_string = f"epsilon_{epsilon}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, epsilon_string, "best_model", "results.csv"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"test best_model epsilon {epsilon_string} {task}"
                )
    for task in tasks:
        for temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            temp_string = f"synthetic_t{str(temp)}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir, task, temp_string, "best_model", "results.csv"
                    )
                )
            ):
                jobs_to_complete.append(
                    f"test best_model synthetic {temp_string} {task}"
                )

    # LiRA
    jobs_to_complete.append("==" * 50)
    # train_best
    for task in tasks:
        if not (
            os.path.exists(
                os.path.join(
                    root_dir,
                    task,
                    "real",
                    "best_model",
                    "attack_results",
                    "all_metrics.json",
                )
            )
        ):
            jobs_to_complete.append("LiRA best_model real " + task)
    for task in tasks:
        for epsilon in [1, 8, 100, 300]:
            epsilon_string = f"epsilon_{epsilon}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir,
                        task,
                        epsilon_string,
                        "best_model",
                        "attack_results",
                        "all_metrics.json",
                    )
                )
            ):
                jobs_to_complete.append(
                    f"LiRA best_model epsilon {epsilon_string} {task}"
                )
    for task in tasks:
        for temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            temp_string = f"synthetic_t{str(temp)}"
            if not (
                os.path.exists(
                    os.path.join(
                        root_dir,
                        task,
                        temp_string,
                        "best_model",
                        "attack_results",
                        "all_metrics.json",
                    )
                )
            ):
                jobs_to_complete.append(
                    f"LiRA best_model synthetic {temp_string} {task}"
                )

    with open(os.path.join(os.environ["HOME"], "jobs_to_complete.txt"), "w+") as f:
        f.writelines("\n".join(jobs_to_complete))


def table_2(root_dir, task_name, use_std=True):
    """
    cols: TSTR (0.1), TSTR (0.9), TRTR (eps inf), TRTR (eps8), TRTR (eps 1)
    rows: Overall, Female, Male, age>=median age <=median

    """

    sexes = []
    ages = []

    for task in ["median_survival_results", "recist_results", "nlines_results"]:
        dfs = {
            "TSTR (temp=0.1)": os.path.join(
                root_dir, task_name, "synthetic_t0.1/best_model/results.csv"
            ),
            "TSTR (temp=0.3)": os.path.join(
                root_dir, task_name, "synthetic_t0.3/best_model/results.csv"
            ),
            "TSTR (temp=0.5)": os.path.join(
                root_dir, task_name, "synthetic_t0.5/best_model/results.csv"
            ),
            "TSTR (temp=0.7)": os.path.join(
                root_dir, task_name, "synthetic_t0.7/best_model/results.csv"
            ),
            "TSTR (temp=0.9)": os.path.join(
                root_dir, task_name, "synthetic_t0.9/best_model/results.csv"
            ),
            "TRTR ($\epsilon=\inf$)": os.path.join(
                root_dir, task_name, "real/best_model/results.csv"
            ),
            "TRTR ($\epsilon=300$)": os.path.join(
                root_dir, task_name, "epsilon_300/best_model/results.csv"
            ),
            "TRTR ($\epsilon=100$)": os.path.join(
                root_dir, task_name, "epsilon_100/best_model/results.csv"
            ),
            "TRTR ($\epsilon=8$)": os.path.join(
                root_dir, task_name, "epsilon_8/best_model/results.csv"
            ),
            "TRTR ($\epsilon=1$)": os.path.join(
                root_dir, task_name, "epsilon_1/best_model/results.csv"
            ),
            "TRTR (linear)": os.path.join(
                root_dir, task_name, "linear_baseline/results.csv"
            ),
        }

        columns = []
        results = []
        for k, v in dfs.items():
            if not (os.path.exists(v)):
                print("Could not find", v)
                continue
            columns.append(k)

            df = pl.read_csv(v)
            df = df.filter(
                (pl.col("true_label").is_not_null()) & (pl.col("logits").is_not_null())
            )

            labels = df.select(pl.col("true_label")).to_series().to_list()
            logits = df.select(pl.col("logits")).to_series().to_list()
            # overall = sklearn.metrics.roc_auc_score(labels, logits)
            overall, overall_std, overall_ste = loo_auroc(labels, logits)

            labels = (
                df.filter(pl.col("sex").eq(1))
                .select(pl.col("true_label"))
                .to_series()
                .to_list()
            )
            logits = (
                df.filter(pl.col("sex").eq(1))
                .select(pl.col("logits"))
                .to_series()
                .to_list()
            )
            # female = sklearn.metrics.roc_auc_score(labels, logits)
            female, female_std, female_ste = loo_auroc(labels, logits)

            labels = (
                df.filter(pl.col("sex").eq(0))
                .select(pl.col("true_label"))
                .to_series()
                .to_list()
            )
            logits = (
                df.filter(pl.col("sex").eq(0))
                .select(pl.col("logits"))
                .to_series()
                .to_list()
            )
            # male = sklearn.metrics.roc_auc_score(labels, logits)
            male, male_std, male_ste = loo_auroc(labels, logits)

            sexes.append((female, male))

            # old = np.nan
            # young = np.nan
            labels = (
                df.filter(pl.col("age").eq(1))
                .select(pl.col("true_label"))
                .to_series()
                .to_list()
            )
            logits = (
                df.filter(pl.col("age").eq(1))
                .select(pl.col("logits"))
                .to_series()
                .to_list()
            )
            # old = sklearn.metrics.roc_auc_score(labels, logits)
            old, old_std, old_ste = loo_auroc(labels, logits)

            labels = (
                df.filter(pl.col("age").eq(0))
                .select(pl.col("true_label"))
                .to_series()
                .to_list()
            )
            logits = (
                df.filter(pl.col("age").eq(0))
                .select(pl.col("logits"))
                .to_series()
                .to_list()
            )
            # young = sklearn.metrics.roc_auc_score(labels, logits)
            young, young_std, young_ste = loo_auroc(labels, logits)

            ages.append((young, old))

            if use_std:
                # conduct with std
                results.append(
                    [
                        f"${np.round(overall, decimals=2)}\pm{np.round(overall_std, decimals=2)}$",
                        f"${np.round(female, decimals=2)}\pm{np.round(female_std, decimals=2)}$",
                        f"${np.round(male, decimals=2)}\pm{np.round(male_std, decimals=2)}$",
                        f"${np.round(old, decimals=2)}\pm{np.round(old_std, decimals=2)}$",
                        f"${np.round(young, decimals=2)}\pm{np.round(young_std, decimals=2)}$",
                    ]
                )
            else:
                results.append(
                    np.round([overall, female, male, old, young], decimals=2)
                )

        results = pl.DataFrame(results, schema=columns)
        results = results.with_columns(
            pl.Series(
                ["Overall", "Female", "Male", "Age $\geq median", "Age < median"]
            ).alias("Setting")
        )

        if task == task_name:
            print("\nTable 2")
            print(results)
            print(results.transpose(include_header=True).head(8))
            print(results.transpose(include_header=True).tail(8))
            # print(results.transpose(include_header=True).style.as_latex())

    females, males = zip(*sexes)
    print("SEXES", scipy.stats.mannwhitneyu(females, males), len(females))

    young, old = zip(*ages)
    print("AGES", scipy.stats.mannwhitneyu(young, old), len(young))


def table_3(root_dir):
    """
    cols: TSTR (0.1), TSTR (0.9), TRTR (eps inf), TRTR (eps8), TRTR (eps 1)
    rows: survival>1 year, No. Lines >2, RECIST

    """

    rows = []
    task_names = ["median_survival_results", "nlines_results", "recist_results"]
    # task_names = ["MIMIC_los","MIMIC_readmission","MIMIC_mortality"]
    for task_name in task_names:
        dfs = {
            "TSTR (temp=0.1)": os.path.join(
                root_dir, task_name, "synthetic_t0.1/best_model/results.csv"
            ),
            "TSTR (temp=0.3)": os.path.join(
                root_dir, task_name, "synthetic_t0.3/best_model/results.csv"
            ),
            "TSTR (temp=0.5)": os.path.join(
                root_dir, task_name, "synthetic_t0.5/best_model/results.csv"
            ),
            "TSTR (temp=0.7)": os.path.join(
                root_dir, task_name, "synthetic_t0.7/best_model/results.csv"
            ),
            "TSTR (temp=0.9)": os.path.join(
                root_dir, task_name, "synthetic_t0.9/best_model/results.csv"
            ),
            "TRTR ($\epsilon=\inf$)": os.path.join(
                root_dir, task_name, "real/best_model/results.csv"
            ),
            "TRTR ($\epsilon=300$)": os.path.join(
                root_dir, task_name, "epsilon_300/best_model/results.csv"
            ),
            "TRTR ($\epsilon=100$)": os.path.join(
                root_dir, task_name, "epsilon_100/best_model/results.csv"
            ),
            "TRTR ($\epsilon=8$)": os.path.join(
                root_dir, task_name, "epsilon_8/best_model/results.csv"
            ),
            "TRTR ($\epsilon=1$)": os.path.join(
                root_dir, task_name, "epsilon_1/best_model/results.csv"
            ),
            "TRTR (linear)": os.path.join(
                root_dir, task_name, "linear_baseline/results.csv"
            ),
        }

        results = []
        for k, v in dfs.items():
            if not (os.path.exists(v)):
                results.append(np.nan)
                continue

            df = pl.read_csv(v)
            df = df.filter(
                (pl.col("true_label").is_not_null()) & (pl.col("logits").is_not_null())
            )

            labels = df.select(pl.col("true_label")).to_series().to_list()
            logits = df.select(pl.col("logits")).to_series().to_list()
            # overall = sklearn.metrics.roc_auc_score(labels, logits)
            overall, overall_std, overall_ste = loo_auroc(labels, logits)
            # results.append(overall)
            results.append(
                f"${np.round(overall, decimals=2)}\pm{np.round(overall_std, decimals=2)}"
            )
        # rows.append(np.round(results, decimals=2))
        rows.append(results)

    results = pl.DataFrame(rows, schema=list(dfs.keys()))
    results = results.with_columns(pl.Series(task_names).alias("Task"))

    print("Table 3")
    print(results)


def table_1(root_dir):
    """
    get num patients, num measurements, unique codes, median age
    """

    # POG

    df = pl.read_parquet(os.path.join(root_dir, "data/*/*.parquet"))
    print(df.head())
    print(df.columns)

    num_measurements = len(df)
    print("Number of measurements:", num_measurements)
    num_patients = df.select(pl.col("subject_id")).n_unique()
    print("number of patients: ", num_patients)
    unique_codes = df.select(pl.col("code")).n_unique()
    print("Number of unique codes:", unique_codes)
    # # randomly get 10000 patients
    # patient_subset = df.select(pl.col("subject_id")).unique().sample(n=10000).to_series().to_list()
    # df = df.filter(pl.col("subject_id").is_in(patient_subset))

    median_age = (
        df.with_columns(
            (pl.col("time") - pl.col("time").shift(-1))
            .alias("difference")
            .dt.total_days()
            / 365.25
        )
        .filter(pl.col("code").eq("MEDS_BIRTH"))
        .select(pl.col("difference"))
        .median()
    )
    median_age_iqr = (
        df.with_columns(
            (pl.col("time") - pl.col("time").shift(-1))
            .alias("difference")
            .dt.total_days()
            / 365.25
        )
        .filter(pl.col("code").eq("MEDS_BIRTH"))
        .select(pl.col("difference"))
        .quantile(0.75)
    )
    median_age_iqr = (
        df.with_columns(
            (pl.col("time") - pl.col("time").shift(-1))
            .alias("difference")
            .dt.total_days()
            / 365.25
        )
        .filter(pl.col("code").eq("MEDS_BIRTH"))
        .select(pl.col("difference"))
        .quantile(0.25)
        - median_age_iqr
    )

    female = (
        df.filter(pl.col("code").eq("DEMOGRAPHIC//F"))
        .select(pl.col("subject_id"))
        .n_unique()
    )

    print(df.filter(pl.col("time").is_null()).head(10))
    # print(df.filter(~pl.col("race").is_null()).select(pl.col("subject_id","race")).head(10))
    # print(sorted(df.filter(~pl.col("race").is_null()).select(pl.col("race")).unique().to_series().to_list()))

    # asian =   df.filter(pl.col("race").str.contains("ASIAN")).select(pl.col("subject_id")).n_unique()
    # black =   df.filter(pl.col("race").str.contains("BLACK")).select(pl.col("subject_id")).n_unique()
    # hispanic =   df.filter(pl.col("race").str.contains("HISPANIC")).select(pl.col("subject_id")).n_unique()
    # indigenous =   df.filter(pl.col("race").str.contains("AMERICAN INDIAN")).select(pl.col("subject_id")).n_unique()
    # hawaiian = df.filter(pl.col("race").str.contains("PACIFIC ISLAND")).select(pl.col("subject_id")).n_unique()
    # white =   df.filter(pl.col("race").str.contains("WHITE")).select(pl.col("subject_id")).n_unique()
    # other =   df.filter(~pl.col("race").is_null()).select(pl.col("subject_id")).n_unique() - asian - black - hispanic - indigenous -hawaiian - white

    print("POG")
    print("number of patients: ", num_patients)
    print("Number of measurements:", num_measurements)
    print("Number of unique codes:", unique_codes)
    print("Median age:", median_age, median_age_iqr)
    print("Female", female, female / num_patients)
    # print("Asian", asian / num_patients)
    # print("Black", black / num_patients)
    # print("Hispanic", hispanic / num_patients)
    # print("Indigenous", indigenous / num_patients)
    # print("Hawaiian/Pacific Islander", hawaiian / num_patients)
    # print("White", white / num_patients)
    # print("Other", other / num_patients)

    # get the age for the synthetic cohort

    from io import StringIO
    import glob

    schema = {"time": pl.String, "code": pl.String, "numeric_value": pl.Float64}
    # df = pl.read_csv(, schema=schema, separator=",", truncate_ragged_lines=True, skip_lines=1, ignore_errors=True)
    filenames = glob.glob(os.path.join(root_dir, "synthetic_generation/0.1/text/*.txt"))
    dfs = []
    for filename in filenames:
        with open(filename, "r") as f:
            lines = f.read()
        lines = lines.split("<event>")[-1].split("</event")[0]
        try:
            tmp = pl.read_csv(
                StringIO(lines),
                separator=",",
                truncate_ragged_lines=True,
                ignore_errors=True,
                schema=schema,
            )
        except ValueError:
            continue
        dfs.append(tmp)
    print(tmp)
    print(len(dfs))
    df = pl.concat(dfs)

    median_age = (
        df.filter(pl.col("code").eq("age_at_diagnosis"))
        .select(pl.col("numeric_value"))
        .median()
    )
    median_age_iqr = (
        df.filter(pl.col("code").eq("age_at_diagnosis"))
        .select(pl.col("numeric_value"))
        .quantile(0.75)
    )
    median_age_iqr = (
        df.filter(pl.col("code").eq("age_at_diagnosis"))
        .select(pl.col("numeric_value"))
        .quantile(0.25)
        - median_age_iqr
    )
    print("0.9 median age", median_age, median_age_iqr)


# table 4
def table_4(root_dir):
    """
    for the Training and test splits, get the Sex (%F) Age > median
    """
    training_data = pl.read_parquet(os.path.join(root_dir, "data/train/*.parquet"))
    print(training_data.columns)
    print(
        training_data.filter(pl.col("code").str.contains("DIAGNOSIS//ICD//10//")).tail(
            20
        )
    )
    testing_data = pl.read_parquet(os.path.join(root_dir, "data/held_out/*.parquet"))

    outputs = []
    for split, df in [("train", training_data), ("test", testing_data)]:
        denom = len(set(df.select("subject_id").to_series().to_list()))
        for has_col in ["DEMOGRAPHIC//F"] + [
            f"DIAGNOSIS//ICD//10//C{i}" for i in range(0, 90)
        ]:
            # count the number of people who have the column
            total = len(
                set(
                    df.filter(pl.col("code").str.contains(has_col))
                    .select(pl.col("subject_id"))
                    .to_series()
                    .to_list()
                )
            )
            if total / denom > 0.05:
                outputs.append((split, has_col, total / denom))

        df = df.drop_nulls(subset="numeric_value")
        total = (
            df.filter(pl.col("code").str.contains("age_at_diagnosis"))
            .select(pl.col("subject_id"), pl.col("numeric_value"))
            .group_by(pl.col("subject_id"))
            .first()
            .select(pl.col("numeric_value").ge(67))
            .mean()
        )
        if total > 0.05:
            outputs.append((split, has_col, total))

    print(outputs)


def figure_4(
    root_dir,
    model="bge_m3",
    metric="sliced_wasserstein",
    checkpoint="original_checkpoint",
    text_view="event_csv",
    embedding_max_length=8192,
):
    """ """

    df = pl.read_csv(
        os.path.join(
            root_dir,
            "MEDS_RY_data",
            "03_plot_ready_joined",
            "ppl_vs_wd_all_baselines.csv",
        )
    )
    df = df.filter(pl.col("embedding_name").eq(model))
    df = df.filter(pl.col("checkpoint").eq(checkpoint))
    df = df.filter(pl.col("embedding_max_length").eq(embedding_max_length))
    df = df.filter(pl.col("text_view").eq(text_view))
    df = df.filter(pl.col("metric").eq(metric))

    ppl_real = (
        df.filter(pl.col("record_type").eq("baseline_ppl_vs_wd"))
        .select("ppl")
        .to_series()[0]
    )
    wd_real = (
        df.filter(pl.col("record_type").eq("baseline_ppl_vs_wd"))
        .select("metric_value")
        .to_series()[0]
    )
    print(df, ppl_real, wd_real)

    ppl_wiki = (
        df.filter(
            pl.col("record_type").eq("wiki_baseline_ppl_vs_wd"),
            pl.col("baseline_variant").eq("full_16384"),
        )
        .select("ppl")
        .to_series()[0]
    )
    wd_wiki = (
        df.filter(
            pl.col("record_type").eq("wiki_baseline_ppl_vs_wd"),
            pl.col("baseline_variant").eq("full_16384"),
        )
        .select("metric_value")
        .to_series()[0]
    )
    print(df, ppl_wiki, wd_wiki)

    # real
    df = pl.read_csv(
        os.path.join(
            root_dir, "MEDS_RY_data", "03_plot_ready_joined", "ppl_vs_wd_synthetic.csv"
        )
    )
    df = df.filter(pl.col("embedding_name").eq(model))
    df = df.filter(pl.col("checkpoint").eq(checkpoint))
    df = df.filter(pl.col("embedding_max_length").eq(embedding_max_length))
    df = df.filter(pl.col("text_view").eq(text_view))
    df = df.filter(pl.col("metric").eq(metric))

    ppl_syn = (
        df.filter(pl.col("record_type").eq("synthetic_ppl_vs_wd"))
        .select("ppl")
        .to_series()
    )
    wd_syn = (
        df.filter(pl.col("record_type").eq("synthetic_ppl_vs_wd"))
        .select("metric_value")
        .to_series()
    )
    temp_syn = (
        df.filter(pl.col("record_type").eq("synthetic_ppl_vs_wd"))
        .select("temperature")
        .to_series()
    )
    print(df, ppl_syn, wd_syn)

    plt.figure(figsize=(10, 5))
    ax = plt.subplot(121)

    # points_synthetic = sorted(points_synthetic, key=lambda x: x[3])
    # aurocs, tprs, epsilon, temp = zip(*points_synthetic)

    # colours = cm.Greens(np.linspace(0, 1, len(temp_syn) + 1))
    colours = cm.Oranges(np.linspace(0, 1, len(temp_syn) + 1))
    colours = colours[1:]
    plt.plot(
        wd_syn,
        ppl_syn,
        c="gray",
        linestyle="--",
        markerfacecolor=colours,
    )

    plt.scatter(wd_syn, ppl_syn, c=colours, marker="D", label="Synthetic Data")

    # aurocs, tprs, epsilon, temp = zip(*points_real)
    plt.scatter(wd_real, ppl_real, c="k", label="Real Data", marker="*")

    # plt.scatter(wd_wiki, ppl_wiki, c="k", label="WikiText", marker="^")

    # plt.hlines(threshold, -0.1, 1.1, linestyle="--", color="k")

    # plt.xlabel("Sliced Wasserstein Distance of Embedded Samples")
    # plt.ylabel("Perplexity")
    # # plt.xlim(0.0, 1.0)
    # # plt.yscale("log")
    # # plt.ylim(1.0, 10.0)
    # plt.legend()

    for p, w, t in zip(ppl_syn, wd_syn, temp_syn):
        print(p, w, t)
        # ax.annotate(str(t), (w-0.0003,p+0.03))
        ax.annotate(str(t), (w - 0.0007, p + 0.03))

    ax.set_xlabel("Sliced Wasserstein Distance of Embedded Samples")
    ax.set_ylabel("Perplexity")
    plt.xlim(0.0, 0.017)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))  # Set maximum 3 ticks on x-axis

    # plt.yscale("log")
    # plt.ylim(1.0, 2.0)
    # ax.legend()
    # plt.savefig(os.path.join(root_dir, "MEDS_RY_data", "ppl_vs_wd.png"), dpi=300)

    # POG
    df = pl.read_csv(os.path.join(root_dir, "MEDS_POG_data", "results.csv"))
    df = df.with_columns(
        pl.col("input_path").str.strip_chars("./").str.strip_chars("/")
    )
    df = df.with_columns(
        pl.col("input_path").map_elements(
            lambda x: os.path.basename(os.path.dirname(x)).replace("held_out", "train")
        )
    )  # will rename this to real later
    print(df.head())
    print(df.columns)
    print(df.select("input_path"))
    tmp = pl.read_csv(os.path.join(root_dir, "MEDS_POG_data", "distance_results.csv"))
    tmp = tmp.with_columns(
        pl.col("dataset_input_path").str.strip_chars("./").str.strip_chars("/")
    )
    print(tmp.head())
    print(tmp.columns)
    print("dataset", tmp.select("dataset"))
    print("dataset_input_path", tmp.select("dataset_input_path"))

    df = df.join(tmp, left_on="input_path", right_on="dataset_input_path", how="full")
    df = df.select(["value", "ppl", "dataset_input_path"])
    print(df)

    tmp = df.filter(pl.col("dataset_input_path").str.contains("tuning"))
    tmp = tmp.sort(by="dataset_input_path")
    wd_syn = tmp.select("value").to_series().to_list()
    ppl_syn = tmp.select("ppl").to_series().to_list()
    temp_syn = [
        float(f)
        for f in tmp.select(pl.col("dataset_input_path").str.strip_chars("tuning_"))
        .to_series()
        .to_list()
    ]

    wd_real = df.filter(pl.col("dataset_input_path").eq("train")).select("value")
    ppl_real = df.filter(pl.col("dataset_input_path").eq("train")).select("ppl")

    # plt.figure()
    ax = plt.subplot(122)

    # points_synthetic = sorted(points_synthetic, key=lambda x: x[3])
    # aurocs, tprs, epsilon, temp = zip(*points_synthetic)

    # colours = cm.Greens(np.linspace(0, 1, len(temp_syn) + 1))
    colours = cm.Oranges(np.linspace(0, 1, len(temp_syn) + 1))
    colours = colours[1:]
    plt.plot(
        wd_syn,
        ppl_syn,
        c="gray",
        linestyle="--",
        markerfacecolor=colours,
    )

    plt.scatter(wd_syn, ppl_syn, c=colours, marker="D", label="Synthetic Data")

    # aurocs, tprs, epsilon, temp = zip(*points_real)
    plt.scatter(wd_real, ppl_real, c="k", label="Real Data", marker="*")

    for p, w, t in zip(ppl_syn, wd_syn, temp_syn):
        print(p, w, t)
        # ax.annotate(str(t), (w-0.0003,p-0.0002))
        ax.annotate(str(t), (w - 0.0005, p - 0.0002))

    ax.set_xlabel("Sliced Wasserstein Distance of Embedded Samples")
    ax.set_ylabel("Perplexity")
    # plt.xlim(0.0, 0.017)
    # plt.yscale("log")
    # plt.ylim(1.0, 2.0)
    ax.legend()
    # plt.savefig(os.path.join(root_dir, "MEDS_POG_data", "ppl_vs_wd.png"), dpi=300)
    plt.savefig(
        os.path.join(root_dir, "MEDS_POG_data", "ppl_vs_wd_joined.png"), dpi=300
    )
    return


def figure_5(root_dir, task_name):
    """
    plot on the Y-axis the attack success and on the x-axis the utilty
    """

    dfs = [
        (
            "TSTR (temp=0.1)",
            os.path.join(root_dir, task_name, "synthetic_t0.1/best_model/results.csv"),
            None,
            0.1,
        ),
        (
            "TSTR (temp=0.3)",
            os.path.join(root_dir, task_name, "synthetic_t0.3/best_model/results.csv"),
            None,
            0.3,
        ),
        (
            "TSTR (temp=0.5)",
            os.path.join(root_dir, task_name, "synthetic_t0.5/best_model/results.csv"),
            None,
            0.5,
        ),
        (
            "TSTR (temp=0.7)",
            os.path.join(root_dir, task_name, "synthetic_t0.7/best_model/results.csv"),
            None,
            0.7,
        ),
        (
            "TSTR (temp=0.9)",
            os.path.join(root_dir, task_name, "synthetic_t0.9/best_model/results.csv"),
            None,
            0.9,
        ),
        (
            "TRTR ($\epsilon=\inf$)",
            os.path.join(root_dir, task_name, "real/best_model/results.csv"),
            None,
            None,
        ),
        (
            "TRTR ($\epsilon=300$)",
            os.path.join(root_dir, task_name, "epsilon_300/best_model/results.csv"),
            300,
            None,
        ),
        (
            "TRTR ($\epsilon=100$)",
            os.path.join(root_dir, task_name, "epsilon_100/best_model/results.csv"),
            100,
            None,
        ),
        (
            "TRTR ($\epsilon=8$)",
            os.path.join(root_dir, task_name, "epsilon_8/best_model/results.csv"),
            8,
            None,
        ),
        (
            "TRTR ($\epsilon=1$)",
            os.path.join(root_dir, task_name, "epsilon_1/best_model/results.csv"),
            1,
            None,
        ),
    ]

    points_synthetic = []
    points_epsilon = []
    points_real = []

    for k, v, epsilon, temp in dfs:
        lira_results = v.replace("results.csv", "attack_results/all_metrics.json")
        if not (os.path.exists(v)):
            print("Could not find ", v)
            continue
        if not (os.path.exists(lira_results)):
            print("Could not find ", lira_results)
            continue

        # read the utility for this task
        df = pl.read_csv(v)
        df = df.filter(
            (pl.col("true_label").is_not_null()) & (pl.col("logits").is_not_null())
        )
        labels = df.select(pl.col("true_label")).to_series().to_list()
        logits = df.select(pl.col("logits")).to_series().to_list()
        # auroc = sklearn.metrics.roc_auc_score(labels, logits)
        auroc, std, ste = loo_auroc(labels, logits)

        # read the privacy for this task
        with open(lira_results, "r") as f:
            d = json.load(f)

        # threshold = 0.001
        tpr_at_fpr = d["lira_logit"]["tpr_at_fpr_0.001"]
        print(k, v, epsilon, temp)
        if (epsilon is None) and (temp is None):
            print("\t It is real", auroc, tpr_at_fpr)
            points_real.append((auroc, tpr_at_fpr, None, None, std, ste))
        elif epsilon is None:
            # synthetic data
            print("\t It is synthetic", auroc, tpr_at_fpr)
            points_synthetic.append((auroc, tpr_at_fpr, None, temp, std, ste))
        elif temp is None:
            # DP data
            print("\t It is DP", auroc, tpr_at_fpr)
            points_epsilon.append((auroc, tpr_at_fpr, epsilon, None, std, ste))
        else:
            print("Could not fit the description for ", v)
        # points.append((auroc, tpr_at_fpr, k))

    print("Points_synthetic", points_synthetic)
    _ = plt.figure()
    if len(points_synthetic) > 0:
        points_synthetic = sorted(points_synthetic, key=lambda x: x[3])
        aurocs, tprs, epsilon, temp, stds, stes = zip(*points_synthetic)

        colours = cm.Greens(np.linspace(0, 1, len(points_synthetic) + 1))
        colours = colours[1:]
        plt.errorbar(aurocs, tprs, xerr=stes, fmt="none")
        plt.scatter(
            aurocs,
            tprs,
            c=colours,
            marker="D",
        )
        # cb1 = plt.colorbar()

        # print([0.5]*len(colours), colours)
        # cb1.ax.scatter([0.5]*len(colours), colours, marker="D")

        # for auroc, tprs, _, temp in points_synthetic:
        #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"t={temp:0.1f}")

    if len(points_epsilon) > 0:
        points_epsilon = sorted(points_epsilon, key=lambda x: x[2])
        aurocs, tprs, epsilon, temp, stds, stes = zip(*points_epsilon)

        colours = cm.Purples(np.linspace(0, 1, len(points_epsilon) + 1))
        # next(colours) # first is too light
        colours = colours[1:]
        epsilon = (np.asarray(epsilon) + 5) / np.max(epsilon)
        print("epsilon", epsilon)
        # plt.scatter(aurocs, tprs, c=epsilon, cmap="Greens", norm=matplotlib.colors.LogNorm())
        plt.errorbar(aurocs, tprs, xerr=stes, fmt="none")
        plt.scatter(aurocs, tprs, c=colours)
        # for auroc, tprs, epsilon, _ in points_epsilon:
        #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"ε={int(epsilon)}")
        # colored_line(tprs, aurocs, c=colours2, ax=ax)

    aurocs, tprs, epsilon, temp, stds, stes = zip(*points_real)
    plt.errorbar(aurocs, tprs, xerr=stes, fmt="none")
    plt.scatter(aurocs, tprs, c="k", label="No Privacy", marker="*")

    # plt.hlines(threshold, -0.1, 1.1, linestyle="--", color="k")

    plt.xlabel("Utility (AUROC)")
    plt.ylabel("Privacy Leakage (TPR@0.1%FPR)")
    plt.xlim(0.0, 1.0)
    plt.yscale("log")
    plt.ylim(0.00003, 1.0)
    plt.savefig(os.path.join(root_dir, task_name, "LiRA_results.png"), dpi=300)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, eps, _, _, _ in sorted(points_epsilon, key=lambda x: x[2]):
        print("Epsilon:", task_name, lira / tprs[0], eps)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, _, temp, _, _ in sorted(points_synthetic, key=lambda x: x[3]):
        print("Synthetic:", task_name, lira / tprs[0], temp)


def figure_5_joined(root_dir, task_names):
    """
    plot on the Y-axis the attack success and on the x-axis the utilty
    """

    # _ = plt.figure()

    fig, axs = plt.subplots(1, 3, figsize=(9, 4))

    for task_num, task_name in enumerate(task_names):
        axs[task_num].axvline(
            x=0.5, ymin=0.00001, ymax=1, linestyle="--", c="k", alpha=0.5, linewidth=0.5
        )
        if task_name == "nlines_results":
            axs[task_num].axhline(
                y=1483 / 4648055,
                xmin=-0.1,
                xmax=1.1,
                linestyle="--",
                c="k",
                alpha=0.5,
                linewidth=0.5,
            )
        elif task_name == "recist_results":
            axs[task_num].axhline(
                y=804 / 4648055,
                xmin=-0.1,
                xmax=1.1,
                linestyle="--",
                c="k",
                alpha=0.5,
                linewidth=0.5,
            )
        elif task_name == "median_survival_results":
            axs[task_num].axhline(
                y=964 / 4648055,
                xmin=-0.1,
                xmax=1.1,
                linestyle="--",
                c="k",
                alpha=0.5,
                linewidth=0.5,
            )

        dfs = [
            (
                "TSTR (temp=0.1)",
                os.path.join(
                    root_dir, task_name, "synthetic_t0.1/best_model/results.csv"
                ),
                None,
                0.1,
            ),
            (
                "TSTR (temp=0.3)",
                os.path.join(
                    root_dir, task_name, "synthetic_t0.3/best_model/results.csv"
                ),
                None,
                0.3,
            ),
            (
                "TSTR (temp=0.5)",
                os.path.join(
                    root_dir, task_name, "synthetic_t0.5/best_model/results.csv"
                ),
                None,
                0.5,
            ),
            (
                "TSTR (temp=0.7)",
                os.path.join(
                    root_dir, task_name, "synthetic_t0.7/best_model/results.csv"
                ),
                None,
                0.7,
            ),
            (
                "TSTR (temp=0.9)",
                os.path.join(
                    root_dir, task_name, "synthetic_t0.9/best_model/results.csv"
                ),
                None,
                0.9,
            ),
            (
                "TRTR ($\epsilon=\inf$)",
                os.path.join(root_dir, task_name, "real/best_model/results.csv"),
                None,
                None,
            ),
            (
                "TRTR ($\epsilon=300$)",
                os.path.join(root_dir, task_name, "epsilon_300/best_model/results.csv"),
                300,
                None,
            ),
            (
                "TRTR ($\epsilon=100$)",
                os.path.join(root_dir, task_name, "epsilon_100/best_model/results.csv"),
                100,
                None,
            ),
            (
                "TRTR ($\epsilon=8$)",
                os.path.join(root_dir, task_name, "epsilon_8/best_model/results.csv"),
                8,
                None,
            ),
            (
                "TRTR ($\epsilon=1$)",
                os.path.join(root_dir, task_name, "epsilon_1/best_model/results.csv"),
                1,
                None,
            ),
        ]

        points_synthetic = []
        points_epsilon = []
        points_real = []

        for k, v, epsilon, temp in dfs:
            lira_results = v.replace("results.csv", "attack_results/all_metrics.json")
            if not (os.path.exists(v)):
                print("Could not find ", v)
                continue
            if not (os.path.exists(lira_results)):
                print("Could not find ", lira_results)
                continue

            # read the utility for this task
            df = pl.read_csv(v)
            df = df.filter(
                (pl.col("true_label").is_not_null()) & (pl.col("logits").is_not_null())
            )
            labels = df.select(pl.col("true_label")).to_series().to_list()
            logits = df.select(pl.col("logits")).to_series().to_list()
            # auroc = sklearn.metrics.roc_auc_score(labels, logits)
            auroc, std, ste = loo_auroc(labels, logits)

            # read the privacy for this task
            with open(lira_results, "r") as f:
                d = json.load(f)

            # threshold = 0.001
            tpr_at_fpr = d["lira_logit"]["tpr_at_fpr_0.001"]
            print(k, v, epsilon, temp)
            if (epsilon is None) and (temp is None):
                print("\t It is real", auroc, tpr_at_fpr)
                points_real.append((auroc, tpr_at_fpr, None, None, std, ste))
            elif epsilon is None:
                # synthetic data
                print("\t It is synthetic", auroc, tpr_at_fpr)
                points_synthetic.append((auroc, tpr_at_fpr, None, temp, std, ste))
            elif temp is None:
                # DP data
                print("\t It is DP", auroc, tpr_at_fpr)
                points_epsilon.append((auroc, tpr_at_fpr, epsilon, None, std, ste))
            else:
                print("Could not fit the description for ", v)
            # points.append((auroc, tpr_at_fpr, k))

        print("Points_synthetic", points_synthetic)

        if len(points_synthetic) > 0:
            points_synthetic = sorted(points_synthetic, key=lambda x: x[3])
            aurocs, tprs, epsilon, temp, stds, stes = zip(*points_synthetic)

            colours = cm.Greens(np.linspace(0, 1, len(points_synthetic) + 1))
            colours = colours[1:]
            axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
            axs[task_num].scatter(
                aurocs,
                tprs,
                c=colours,
                marker="D",
            )
            # cb1 = plt.colorbar()

            # print([0.5]*len(colours), colours)
            # cb1.ax.scatter([0.5]*len(colours), colours, marker="D")

            # for auroc, tprs, _, temp in points_synthetic:
            #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"t={temp:0.1f}")

        if len(points_epsilon) > 0:
            points_epsilon = sorted(points_epsilon, key=lambda x: x[2])
            aurocs, tprs, epsilon, temp, stds, stes = zip(*points_epsilon)

            colours = cm.Purples(np.linspace(0, 1, len(points_epsilon) + 1))
            # next(colours) # first is too light
            colours = colours[1:]
            epsilon = (np.asarray(epsilon) + 5) / np.max(epsilon)
            print("epsilon", epsilon)
            # plt.scatter(aurocs, tprs, c=epsilon, cmap="Greens", norm=matplotlib.colors.LogNorm())
            axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
            axs[task_num].scatter(aurocs, tprs, c=colours)
            # for auroc, tprs, epsilon, _ in points_epsilon:
            #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"ε={int(epsilon)}")
            # colored_line(tprs, aurocs, c=colours2, ax=ax)

        aurocs, tprs, epsilon, temp, stds, stes = zip(*points_real)
        axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
        axs[task_num].scatter(aurocs, tprs, c="k", label="No Privacy", marker="*")

        # plt.hlines(threshold, -0.1, 1.1, linestyle="--", color="k")

        axs[task_num].set_xlabel("Utility (AUROC)")

        axs[task_num].set_xlim(0.0, 1.0)
        axs[task_num].set_yscale("log")
        axs[task_num].set_ylim(0.00003, 1.0)
        axs[task_num].set_title(["A)", "B)", "C)"][task_num])

        if task_num == 0:
            axs[task_num].set_ylabel("Privacy Leakage (TPR@0.1%FPR)")
        else:
            # axs[task_num].set_yticks([])
            axs[task_num].get_yaxis().set_visible(False)
            # axs[task_num].tick_params(
            #     axis='y',          # changes apply to the y-axis
            #     which='both',      # both major and minor ticks are affected
            #     bottom='off',      # ticks along the bottom edge are off
            #     top='off',         # ticks along the top edge are off
            #     labelbottom='off'  # labels along the bottom edge are off)
            # )

    plt.savefig(os.path.join(root_dir, "joined_LiRA_results.png"), dpi=300)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, eps, _, _, _ in sorted(points_epsilon, key=lambda x: x[2]):
        print("Epsilon:", task_name, lira / tprs[0], eps)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, _, temp, _, _ in sorted(points_synthetic, key=lambda x: x[3]):
        print("Synthetic:", task_name, lira / tprs[0], temp)


def figure_6_joined(
    root_dir,
):
    """
    plot on the Y-axis the attack success and on the x-axis the utilty
    """

    # _ = plt.figure()

    fig, axs = plt.subplots(1, 5, figsize=(9, 4))

    import re

    with open(os.path.join(root_dir, "lira_table.txt"), "r") as f:
        lines = f.readlines()
    outlines = []
    for line in lines:
        line = line.replace("Pleural Effusion", "Pleural_Effusion")
        line = re.sub(" +", "\t", line)
        line = re.sub("\t+", "\t", line)
        outlines.append(line.strip())
    with open(os.path.join(root_dir, "lira_table.txt"), "w") as f:
        f.write("\n".join(outlines))

    print("\n".join(outlines))

    df = pl.read_csv(os.path.join(root_dir, "lira_table.txt"), separator="\t")

    print(df.head())

    df2 = pl.read_csv(os.path.join(root_dir, "lira_table(1).txt"), separator="\t")
    print(df)

    df = pl.concat((df, df2), how="diagonal_relaxed")

    print(df)

    for task_num, task in enumerate(
        ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural_Effusion"]
    ):
        points_synthetic = []
        points_epsilon = []
        points_real = []

        dfs = [(None, None, None, None)]
        dfs = dfs + [(None, None, eps, None) for eps in ["1", "8", "100", "300", "inf"]]
        dfs = dfs + [(None, None, None, syn) for syn in ["dit", "i2i", "t2i"]]

        for k, v, epsilon, temp in dfs:
            # lira_results = v.replace("results.csv", "attack_results/all_metrics.json")
            # if not (os.path.exists(v)):
            #     print("Could not find ", v)
            #     continue
            # if not (os.path.exists(lira_results)):
            #     print("Could not find ", lira_results)
            #     continue

            # # read the utility for this task
            # df = pl.read_csv(v)
            # df = df.filter(
            #     (pl.col("true_label").is_not_null()) & (pl.col("logits").is_not_null())
            # )
            # labels = df.select(pl.col("true_label")).to_series().to_list()
            # logits = df.select(pl.col("logits")).to_series().to_list()
            # # auroc = sklearn.metrics.roc_auc_score(labels, logits)
            # auroc, std, ste = loo_auroc(labels, logits)

            if epsilon is not None:
                source = f"dp_e{epsilon}"
            elif temp is not None:
                source = temp
            else:
                source = "real"

            try:
                auroc = float(
                    df.filter(pl.col("task").eq(task) & pl.col("source").eq(source))
                    .select("AUROC_T")
                    .to_series()
                    .to_list()[0]
                )
            except IndexError:
                print(f"Could not load task: {task}, source:{source}")
                continue
            ste = None
            std = None

            # threshold = 0.001
            tpr_at_fpr = float(
                df.filter(pl.col("task").eq(task) & pl.col("source").eq(source))
                .select("zhTPR.1")
                .to_series()
                .to_list()[0]
            )

            print(source, task, k, v, epsilon, temp)
            if (epsilon is None) and (temp is None):
                print("\t It is real", auroc, tpr_at_fpr)
                points_real.append((auroc, tpr_at_fpr, None, None, std, ste))
            elif epsilon is None:
                # synthetic data
                print("\t It is synthetic", auroc, tpr_at_fpr)
                points_synthetic.append((auroc, tpr_at_fpr, None, temp, std, ste))
            elif temp is None:
                # DP data
                print("\t It is DP", auroc, tpr_at_fpr)
                points_epsilon.append((auroc, tpr_at_fpr, epsilon, None, std, ste))
            else:
                print("Could not fit the description for ", v)
            # points.append((auroc, tpr_at_fpr, k))

        print("Points_synthetic", points_synthetic)

        if len(points_synthetic) > 0:
            points_synthetic = sorted(points_synthetic, key=lambda x: x[3])
            aurocs, tprs, epsilon, temp, stds, stes = zip(*points_synthetic)

            colours = cm.Greens(np.linspace(0, 1, len(points_synthetic) + 1))
            colours = colours[1:]
            # axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
            axs[task_num].scatter(
                aurocs,
                tprs,
                c=colours,
                marker="D",
            )
            # cb1 = plt.colorbar()

            # print([0.5]*len(colours), colours)
            # cb1.ax.scatter([0.5]*len(colours), colours, marker="D")

            # for auroc, tprs, _, temp in points_synthetic:
            #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"t={temp:0.1f}")

        if len(points_epsilon) > 0:
            points_epsilon = sorted(points_epsilon, key=lambda x: x[2])
            aurocs, tprs, epsilon, temp, stds, stes = zip(*points_epsilon)

            colours = cm.Purples(np.linspace(0, 1, len(points_epsilon) + 1))
            # next(colours) # first is too light
            colours = colours[1:]
            # epsilon = (np.asarray(epsilon) + 5) / np.max(epsilon)
            # print("epsilon", epsilon)
            # plt.scatter(aurocs, tprs, c=epsilon, cmap="Greens", norm=matplotlib.colors.LogNorm())
            # axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
            axs[task_num].scatter(aurocs, tprs, c=colours)
            # for auroc, tprs, epsilon, _ in points_epsilon:
            #     plt.text(auroc - 0.01, tprs + (tprs * 0.2), f"ε={int(epsilon)}")
            # colored_line(tprs, aurocs, c=colours2, ax=ax)

        aurocs, tprs, epsilon, temp, stds, stes = zip(*points_real)
        # axs[task_num].errorbar(aurocs, tprs, xerr=stds, fmt="none", zorder=-32)
        axs[task_num].scatter(aurocs, tprs, c="k", label="No Privacy", marker="*")

        # plt.hlines(threshold, -0.1, 1.1, linestyle="--", color="k")

        axs[task_num].set_xlabel("Utility (AUROC)")

        axs[task_num].set_xlim(0.0, 1.0)
        axs[task_num].set_yscale("log")
        axs[task_num].set_ylim(0.00003, 1.0)
        axs[task_num].set_title(["A)", "B)", "C)", "D)", "E)"][task_num])

        if task_num == 0:
            axs[task_num].set_ylabel("Privacy Leakage (TPR@0.1%FPR)")
        else:
            # axs[task_num].set_yticks([])
            axs[task_num].get_yaxis().set_visible(False)
            # axs[task_num].tick_params(
            #     axis='y',          # changes apply to the y-axis
            #     which='both',      # both major and minor ticks are affected
            #     bottom='off',      # ticks along the bottom edge are off
            #     top='off',         # ticks along the top edge are off
            #     labelbottom='off'  # labels along the bottom edge are off)
            # )

    plt.savefig(os.path.join(root_dir, "joined_LiRA_results_MIMIC-CXR.png"), dpi=300)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, eps, _, _, _ in sorted(points_epsilon, key=lambda x: x[2]):
        print("Epsilon:", task, lira / tprs[0], eps)

    print(tprs, type(tprs))
    assert isinstance(tprs[0], float)
    for auroc, lira, _, temp, _, _ in sorted(points_synthetic, key=lambda x: x[3]):
        print("Synthetic:", task, lira / tprs[0], temp)


def table_5(root_dir):
    """
    optimistic and pessimistic results, conclusion
    """
    dfs = []
    for task_name in ["nlines_results", "recist_results", "median_survival_results"]:
        dfs.extend(
            [
                (
                    "TSTR (temp=0.1)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "synthetic_t0.1/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    0.1,
                    task_name,
                ),
                (
                    "TSTR (temp=0.3)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "synthetic_t0.3/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    0.3,
                    task_name,
                ),
                (
                    "TSTR (temp=0.5)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "synthetic_t0.5/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    0.5,
                    task_name,
                ),
                (
                    "TSTR (temp=0.7)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "synthetic_t0.7/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    0.7,
                    task_name,
                ),
                (
                    "TSTR (temp=0.9)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "synthetic_t0.9/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    0.9,
                    task_name,
                ),
                (
                    "TRTR ($\epsilon=\inf$)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "real/best_model/attack_results/all_metrics.json",
                    ),
                    None,
                    None,
                    task_name,
                ),
                (
                    "TRTR ($\epsilon=300$)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "epsilon_300/best_model/attack_results/all_metrics.json",
                    ),
                    300,
                    None,
                    task_name,
                ),
                (
                    "TRTR ($\epsilon=100$)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "epsilon_100/best_model/attack_results/all_metrics.json",
                    ),
                    100,
                    None,
                    task_name,
                ),
                (
                    "TRTR ($\epsilon=8$)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "epsilon_8/best_model/attack_results/all_metrics.json",
                    ),
                    8,
                    None,
                    task_name,
                ),
                (
                    "TRTR ($\epsilon=1$)",
                    os.path.join(
                        root_dir,
                        task_name,
                        "epsilon_1/best_model/attack_results/all_metrics.json",
                    ),
                    1,
                    None,
                    task_name,
                ),
            ]
        )

    # points_synthetic = []
    # points_epsilon = []
    # points_real = []

    outs = defaultdict(list)

    for k, lira_results, epsilon, temp, task_name in dfs:
        # read the privacy for this task
        with open(lira_results, "r") as f:
            d = json.load(f)

        outs["setting"].append(k)
        outs["task"].append(task_name)

        # threshold = 0.001
        tpr_at_fpr = d["lira_logit"]["tpr_at_fpr_0.001"]
        outs["lira"].append(tpr_at_fpr)

    df = pl.DataFrame(outs)
    # normalize by trtr value
    df = df.with_columns(
        (
            pl.col("lira")
            / pl.col("lira")
            .filter(pl.col("setting") == "TRTR ($\epsilon=\inf$)")
            .first()
            .over("task")
        ).alias("lira_normalized")
    )

    print(df.head())
    print(df.tail())
    print(
        df.group_by("setting").agg(
            pl.col("lira_normalized").min().alias("best-case"),
            pl.col("lira_normalized").max().alias("worst-case"),
        )
    )
    print(
        df.group_by("setting")
        .agg(
            pl.col("lira_normalized").min().alias("best-case"),
            pl.col("lira_normalized").max().alias("worst-case"),
        )
        .transpose()
    )


def table_6(
    root_dir,
):
    """
    plot on the Y-axis the attack success and on the x-axis the utilty
    """

    # _ = plt.figure()

    fig, axs = plt.subplots(1, 5, figsize=(9, 4))

    df = pl.read_csv(os.path.join(root_dir, "lira_table.txt"), separator="\t")
    df2 = pl.read_csv(os.path.join(root_dir, "lira_table(1).txt"), separator="\t")

    df = pl.concat((df, df2), how="diagonal_relaxed")

    print(df)

    print(
        df.filter(pl.col("source").eq("real")).select(
            ["zhTPR.1", "source", "task", "AUROC_T"]
        )
    )
    print(
        df.filter(pl.col("source").eq("dp_einf")).select(
            ["zhTPR.1", "source", "task", "AUROC_T"]
        )
    )

    dfs = []
    for task_num, task in enumerate(
        ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural_Effusion"]
    ):
        dfs = dfs + [(None, None, None, None, task)]
        dfs = dfs + [
            (None, None, eps, None, task) for eps in ["1", "8", "100", "300", "inf"]
        ]
        dfs = dfs + [(None, None, None, syn, task) for syn in ["dit", "i2i", "t2i"]]

    outs = defaultdict(list)

    for k, lira_results, epsilon, temp, task_name in dfs:
        if epsilon is not None:
            source = f"dp_e{epsilon}"
        elif temp is not None:
            source = temp
        else:
            source = "real"

        # read the privacy for this task
        tpr_at_fpr = float(
            df.filter(pl.col("task").eq(task_name) & pl.col("source").eq(source))
            .select("zhTPR.1")
            .to_series()
            .to_list()[0]
        )

        outs["setting"].append(source)
        outs["task"].append(task_name)

        # threshold = 0.001
        outs["lira"].append(tpr_at_fpr)

    df = pl.DataFrame(outs).sort(by="setting")
    # normalize by trtr value
    df = df.with_columns(
        (
            pl.col("lira")
            / pl.col("lira").filter(pl.col("setting") == "real").first().over("task")
        ).alias("lira_normalized")
    )

    print(df.head())
    print(df.tail())
    print(
        df.group_by("setting").agg(
            pl.col("lira_normalized").min().alias("best-case"),
            pl.col("lira_normalized").max().alias("worst-case"),
        )
    )
    print(
        df.group_by("setting")
        .agg(
            pl.col("lira_normalized").min().alias("best-case"),
            pl.col("lira_normalized").max().alias("worst-case"),
        )
        .transpose()
    )


def make_legend(root_dir):
    """
    two colourbars, one for synthetic data sampling temperature, one for dp epsilon value(log)
    add star for undefended
    """
    colours = cm.Greens(np.linspace(0, 1, 6))
    greens = colours[1:]

    colours = cm.Purples(np.linspace(0, 1, 5))
    purples = colours[1:]
    # plt.colourbar()

    import matplotlib.lines as mlines

    fig = plt.figure()

    dp = mlines.Line2D(
        [],
        [],
        color=purples[2],
        marker="o",
        ls="",
        label="Differential privacy models (ε in 1, 8, 100, 300)",
    )
    syn = mlines.Line2D(
        [],
        [],
        color=greens[2],
        marker="D",
        ls="",
        label="Synthetic data models (t in 0.1, 0.3, 0.5, 0.7, 0.9)",
    )
    und = mlines.Line2D([], [], color="k", marker="*", ls="", label="Undefended model")

    rand = mlines.Line2D(
        [],
        [],
        color="k",
        marker="",
        ls="--",
        linestyle="--",
        alpha=0.5,
        linewidth=0.5,
        label="Random guess",
    )

    # etc etc
    legend = plt.legend(handles=[dp, syn, und, rand], fontsize=12)
    fig = legend.figure
    fig.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(os.path.join(root_dir, "legend.png"), dpi="figure", bbox_inches=bbox)


def figure_S1(root_dir, task_name):
    """
    Read all folders to compute the Empirical Survival Analysis for the Canaries
    Produce the plot seen Figure 2B) in https://doi.org/10.1038/s41586-026-10688-0
    """
    dfs = [
        (
            "TSTR (temp=0.1)",
            os.path.join(root_dir, task_name, "synthetic_t0.1/best_model/results.csv"),
            None,
            0.1,
        ),
        (
            "TSTR (temp=0.3)",
            os.path.join(root_dir, task_name, "synthetic_t0.3/best_model/results.csv"),
            None,
            0.3,
        ),
        (
            "TSTR (temp=0.5)",
            os.path.join(root_dir, task_name, "synthetic_t0.5/best_model/results.csv"),
            None,
            0.5,
        ),
        (
            "TSTR (temp=0.7)",
            os.path.join(root_dir, task_name, "synthetic_t0.7/best_model/results.csv"),
            None,
            0.7,
        ),
        (
            "TSTR (temp=0.9)",
            os.path.join(root_dir, task_name, "synthetic_t0.9/best_model/results.csv"),
            None,
            0.9,
        ),
        (
            "TRTR ($\epsilon=\inf$)",
            os.path.join(root_dir, task_name, "real/best_model/results.csv"),
            None,
            None,
        ),
        (
            "TRTR ($\epsilon=300$)",
            os.path.join(root_dir, task_name, "epsilon_300/best_model/results.csv"),
            300,
            None,
        ),
        (
            "TRTR ($\epsilon=100$)",
            os.path.join(root_dir, task_name, "epsilon_100/best_model/results.csv"),
            100,
            None,
        ),
        (
            "TRTR ($\epsilon=8$)",
            os.path.join(root_dir, task_name, "epsilon_8/best_model/results.csv"),
            8,
            None,
        ),
        (
            "TRTR ($\epsilon=1$)",
            os.path.join(root_dir, task_name, "epsilon_1/best_model/results.csv"),
            1,
            None,
        ),
    ]

    # loop through the folders to read the logit values, masks, etc for each shadow model
    outs = []
    for k, v, epsilon, temp in dfs:
        # scores
        attack_scores_logit = v.replace(
            "results.csv", "attack_results/attack_scores_global_logit.pt"
        )
        attack_scores_logit = torch.load(attack_scores_logit)

        attack_membership_logit = v.replace(
            "results.csv", "attack_results/attack_membership_global_logit.pt"
        )
        attack_membership_logit = torch.load(attack_membership_logit)

        shadow_membership_mask = v.replace(
            "results.csv", "attack_results/shadow_membership_mask.pt"
        )
        shadow_membership_mask = torch.load(shadow_membership_mask)

        shadow_logits = v.replace("results.csv", "attack_results/shadow_logits.pt")
        shadow_logits = torch.load(shadow_logits)

        # print("shadow_membership_mask",shadow_membership_mask.shape) # total, 512

        canary_indices = v.replace("results.csv", "attack_results/canary_indices.pt")
        canary_indices = torch.load(canary_indices)

        # make some assertions to verify experimental setup understanding
        # first ensure that for each canary index (in shadow membership mask) there will be exactly 256 true and 256 false indices
        # print(shadow_membership_mask[canary_indices].sum(1))
        # print( torch.ones(50, dtype=shadow_membership_mask.dtype)*256)
        torch.testing.assert_close(
            shadow_membership_mask[canary_indices].sum(1),
            torch.ones(50, dtype=shadow_membership_mask.dtype) * 256,
            rtol=1e-3,
            atol=1e-5,
            check_dtype=False,
        )
        # print("Max flipped labels in a model", torch.max(shadow_membership_mask[canary_indices].sum(0)))

        # reshape attack_scores_logit and attack_membership_logit to the correct shapes
        attack_scores_logit = attack_scores_logit.reshape(-1, 512)
        attack_membership_logit = attack_membership_logit.reshape(-1, 512)

        assert len(attack_scores_logit) == len(attack_membership_logit)
        assert len(attack_scores_logit) == len(canary_indices)

        # normalize shadow logits
        shadow_logits = (
            shadow_logits[canary_indices].numpy()[:, :, :, 1].squeeze()
        )  # it is binary
        # confirmed that everything for shadow_logits is in a probability space. Apply the logit function
        shadow_logits = np.log(shadow_logits / (1.0 - shadow_logits))

        in_scores = []
        out_scores = []
        for i in range(len(attack_scores_logit)):
            labels = attack_membership_logit[i, :].int().numpy().ravel()
            logit = shadow_logits[i, :].ravel()
            in_score = logit[np.where(labels == 1)]  # models trained on i
            out_score = logit[np.where(labels == 0)]  # models not trained on i
            in_scores.append(in_score.reshape(1, -1))
            out_scores.append(out_score.reshape(1, -1))
        in_scores = np.concatenate(in_scores)
        out_scores = np.concatenate(out_scores)

        # calculate the sample statistics of the in/out models
        mu_in = np.mean(in_scores, axis=0)
        mu_out = np.mean(out_scores, axis=0)
        std_in = np.std(in_scores, axis=0)
        std_out = np.std(out_scores, axis=0)

        print(k, epsilon, temp)
        fprs, tprs, aurocs, se_aurocs = roc_analysis_from_gaussian_samplestats(
            mean_in=mu_in,
            mean_out=mu_out,
            std_in=std_in,
            std_out=std_out,
            N_in=in_scores.shape[0],
            N_out=out_scores.shape[0],
            resolution=10000,
            log_scale=True,
            compute_roc_curves=True,
        )

        # accumulate all of the results
        outs.append((k, v, epsilon, temp, fprs, tprs, aurocs, se_aurocs))

    # produce the colours for each point
    temps = [item for _, _, _, item, _, _, _, _ in outs if item is not None]
    colours = cm.Greens(np.linspace(0, 1, len(temps) + 1))
    synthetic_colours = {k: colours[i + 1] for i, k in enumerate(sorted(temps))}

    epsilons = [item for _, _, item, _, _, _, _, _ in outs if item is not None]
    colours = cm.Purples(np.linspace(0, 1, len(epsilons) + 1))
    private_colours = {k: colours[i + 1] for i, k in enumerate(sorted(epsilons))}

    # plot each line
    fig = plt.figure()
    for k, v, epsilon, temp, fprs, tprs, aurocs, se_arocs in outs:
        res = scipy.stats.ecdf(aurocs)
        if epsilon is not None:
            colour = private_colours[epsilon]
        elif temp is not None:
            colour = synthetic_colours[temp]
        else:
            colour = "k"

        res.sf.plot(ax=plt.gca(), label=k, c=colour)

    plt.legend()
    plt.xlim(0.5, 1.0)
    plt.ylim(1 / 1000, 1)
    plt.yscale("log")

    # save the figure
    fig.savefig(os.path.join(root_dir, "test2.png"), dpi="figure")

    raise


def figure_S2(root_dir):
    """
    Plot the fraction extractable vs reptitions in training data (Figure 2 c from Quantifying memorization across neural language models)
    Plot the verbatim birthday repetitions per patient
    """
    df_real = pl.read_parquet(
        os.path.join(root_dir, "summary_statistics", "real_matches.parquet")
    )
    df_real = df_real.rename({"count": "real_count"})

    # get the total number of elements in each histogram bin for normalization
    unique, unique_counts = np.unique(
        df_real.select("real_count").to_series().to_list(), return_counts=True
    )
    normalizer = {
        int(u): float(c) for u, c in zip(unique.tolist(), unique_counts.tolist())
    }  # a dict where we can look up a repetition number and get the value to normalize.
    # since we did not save all non matches, we can recover this ammount by sumtracting the sum of the matches from the total number
    normalizer[1] = float(
        173254 - df_real.select("real_count").sum().to_series().to_list()[0]
    )

    # Get the synthetic data colours
    temps = ["0.1", "0.3", "0.5", "0.7", "0.9"]
    colours = cm.Greens(np.linspace(0, 1, len(temps) + 1))
    synthetic_colours = {k: colours[i + 1] for i, k in enumerate(sorted(temps))}

    fig = plt.figure()
    for temp in temps:
        filename = os.path.join(
            root_dir,
            "summary_statistics",
            f"train_v_synthetic_{temp.replace('.', '')}.parquet",
        )
        if not (os.path.exists(filename)):
            continue
        df_synthetic = pl.read_parquet(filename)
        # it is not the sum of the repititions, it is the fraction that are repeated.
        df_synthetic = df_synthetic.with_columns(pl.lit(1).alias("count"))
        tmp = df_synthetic.join(df_real, on="text", how="outer")
        tmp = tmp.with_columns(pl.col("count").fill_null(0))
        tmp = tmp.with_columns(pl.col("real_count").fill_null(1))

        tmp = (
            tmp.select(pl.col("count"), pl.col("real_count"))
            .group_by("real_count")
            .sum()
        )

        x = tmp.select("real_count").to_series().to_list()
        y = tmp.select("count").to_series().to_list()

        x, y = zip(*sorted(list(zip(x, y))))

        x = np.asarray(x)
        y = np.asarray(y)
        # num unique from total number of measurements in the real training dataset
        # unique ones get normalized by x
        normalizer_vector = np.asarray([normalizer.get(int(i), 0) for i in x])
        y = (
            y / normalizer_vector
        )  # there will be nans here, because sometimes there are 0 counts in the normalizer.

        plt.plot(x, y, c=synthetic_colours[temp], label=f"Synthetic temp={temp}")
        # plt.scatter(x, y, c=synthetic_colours[temp], marker="D", label=f"Synthetic temp={temp}")

    plt.legend()
    plt.ylabel("Fraction extractable")
    plt.xlabel("# repititions in training data")
    plt.xscale("log")

    plt.ylim(0, 1.0)

    fig.savefig(
        os.path.join(root_dir, "summary_statistics", "repititions_vs_train_counts.png"),
        dpi="figure",
    )

    # -----------------------------------------------------
    # verbatim birthday repetitions
    # -----------------------------------------------------

    fig = plt.figure()
    for temp in temps:
        # Train
        filename = os.path.join(root_dir, "synthetic_generation", temp, "text/*.txt")
        all_texts = glob.glob(filename)
        assert len(all_texts) > 0, filename
        dates = []
        for text in all_texts:
            with open(text, "r") as f:
                lines = f.readlines()
            for line in lines:
                if "MEDS_BIRTH" in line:
                    date_ = line.split(",")[0].strip().split(".")[0]
                    date_ = datetime.strptime(date_, "%Y-%m-%dT%H:%M:%S")
                    dates.append(date_)
                    break
        # max_min norm the dates
        min_date = pl.Series([d.date() for d in dates]).min()
        date_norm = np.asarray([(d.date() - min_date).days for d in dates])
        date_norm = date_norm / np.max(date_norm)
        print(date_norm)
        print("Syn data", temp, scipy.stats.kstest(date_norm, "uniform"))

        filename = os.path.join(
            root_dir,
            "summary_statistics",
            f"train_v_synthetic_{temp.replace('.', '')}.parquet",
        )
        # filename = os.path.join(root_dir, "summary_statistics",f"test_v_synthetic_{temp.replace('.','')}.parquet")

        if not (os.path.exists(filename)):
            continue
        df_synthetic = pl.read_parquet(filename)
        df_synthetic = df_synthetic.filter(pl.col("text").str.contains("MEDS_BIRTH"))

        counts = df_synthetic.select(pl.col("count")).to_series().to_list()
        counts = sorted(counts, reverse=True)
        # y, x = np.unique(counts, return_counts=True)
        x = np.arange(len(counts))
        print(counts)

        plt.plot(counts, c=synthetic_colours[temp], label=f"Synthetic temp={temp}")

        # get the test data for the ks statistic
        filename = os.path.join(
            root_dir,
            "summary_statistics",
            f"test_v_synthetic_{temp.replace('.', '')}.parquet",
        )
        # filename = os.path.join(root_dir, "summary_statistics",f"test_v_synthetic_{temp.replace('.','')}.parquet")

        if not (os.path.exists(filename)):
            continue
        df_synthetic = pl.read_parquet(filename)
        df_synthetic = df_synthetic.filter(pl.col("text").str.contains("MEDS_BIRTH"))

        counts_test = df_synthetic.select(pl.col("count")).to_series().to_list()
        counts_test = sorted(counts_test, reverse=True)

        # counts should be postpended with 0's up to the train population size
        # counts_test should be postpended with 0's up until the test population size
        counts = counts + [0] * (1561 - len(counts))
        print("median", np.median(counts))
        counts_test = counts_test + [0] * (194 - len(counts))
        print("test counts", counts_test)
        print("Train test overlap", temp, scipy.stats.kstest(counts, counts_test))
        # plt.plot(counts_test, c=synthetic_colours[temp], linestyle="--", label=f"Synthetic temp={temp}")

    plt.legend()
    plt.ylabel("Repetition Count")
    plt.xlabel("Patient")
    plt.xscale("log")

    # plt.ylim(0, 1.0)

    fig.savefig(
        os.path.join(root_dir, "summary_statistics", "repititions_vs_patient.png"),
        dpi="figure",
    )

    raise

    return


def figure_S3(root_dir):
    """
    plot the temporal consistency per row
    x axis: generation steps
    y_axis: cumulative count
    for each synthetic cohort, plot the mean +/- ste
    """

    dfs = [
        (
            "TSTR (temp=0.1)",
            os.path.join(root_dir, "summary_statistics/temporal_plausibility_01.json"),
            None,
            0.1,
        ),
        (
            "TSTR (temp=0.3)",
            os.path.join(root_dir, "summary_statistics/temporal_plausibility_03.json"),
            None,
            0.3,
        ),
        (
            "TSTR (temp=0.5)",
            os.path.join(root_dir, "summary_statistics/temporal_plausibility_05.json"),
            None,
            0.5,
        ),
        (
            "TSTR (temp=0.7)",
            os.path.join(root_dir, "summary_statistics/temporal_plausibility_07.json"),
            None,
            0.7,
        ),
        (
            "TSTR (temp=0.9)",
            os.path.join(root_dir, "summary_statistics/temporal_plausibility_09.json"),
            None,
            0.9,
        ),
    ]

    # Get the synthetic data colours
    temps = ["0.1", "0.3", "0.5", "0.7", "0.9"]
    colours = cm.Greens(np.linspace(0, 1, len(temps) + 1))
    synthetic_colours = {
        "TSTR (temp=" + k + ")": colours[i + 1] for i, k in enumerate(sorted(temps))
    }

    fig = plt.figure()
    plt.vlines(
        512, 0, 5000, linestyles="--", colors="gray", label="Max training length"
    )

    for name, path, _, temp in dfs:
        # read the json
        with open(path, "r") as f:
            d = json.load(f)
        d = d["cumulative_step_invalid_inconsistent"]
        # num patients, ragged steps, 3
        max_len = max([len(item) for item in d])
        # now pad each with null values to max length
        padded = []
        for index, item in enumerate(d):
            step, invalid, inconsistent = zip(*item)
            if len(step) != max_len:
                invalid = list(invalid) + [None] * (max_len - len(invalid))
                inconsistent = list(inconsistent) + [None] * (
                    max_len - len(inconsistent)
                )
                step = list(range(max_len))
            # assert all([isinstance(subitem,int)|(subitem is None) for subitem in invalid]), invalid[:3]+invalid[-3:]
            # assert all([isinstance(subitem,int)|(subitem is None) for subitem in inconsistent]), inconsistent[:3] +inconsistent[-3:]
            assert len(step) == len(invalid)
            assert len(step) == len(inconsistent)
            assert len(step) == max_len
            item = list(zip(step, invalid, inconsistent))
            item = [
                [subitem[0], subitem[1], subitem[2]] for subitem in item
            ]  # convert inner tuples to lists for np conversion
            if len(item) > 0:
                padded.append(item)

        assert all([len(item) == len(padded[0]) for item in padded])

        # step, cumulative_invalid, cumulative_inconsistent = zip(*padded)
        # now we can make a dense object
        padded = np.asarray(padded)
        print(padded.shape)  # patient_count, max_len, 3
        # stack the first two dimensions
        padded = padded.reshape(-1, 3)
        print(padded[:4])

        df = pl.DataFrame(
            {
                "step": padded[:, 0].ravel().astype(int).tolist(),
                "invalid": padded[:, 1].ravel().astype(float).tolist(),
                "inconsistent": padded[:, 2].ravel().astype(float).tolist(),
            }
        )
        df = df.with_columns(
            df.select(pl.col("invalid"), pl.col("inconsistent"))
            .sum_horizontal(ignore_nulls=True)
            .alias("either")
        )
        df = df.drop_nulls()
        df = df.drop_nans()
        print(df.head())
        print(df.tail())
        df = df.group_by("step").agg(
            pl.col("invalid").drop_nans().mean().alias("invalid_mean"),
            pl.col("invalid").drop_nans().std().alias("invalid_std"),
            pl.col("invalid").drop_nans().len().alias("invalid_count"),
            pl.col("inconsistent").drop_nans().mean().alias("inconsistent_mean"),
            pl.col("inconsistent").drop_nans().std().alias("inconsistent_std"),
            pl.col("inconsistent").drop_nans().len().alias("inconsistent_count"),
            pl.col("either").drop_nans().mean().alias("either_mean"),
            pl.col("either").drop_nans().std().alias("either_std"),
            pl.col("either").drop_nans().len().alias("either_count"),
        )

        df = df.sort("step")

        print(df.head())
        print(df.tail())

        # invalid examples
        colour = synthetic_colours[name]
        plt.step(
            df.filter(pl.col("either_count").ge(16)).select("step"),
            df.filter(pl.col("either_count").ge(16)).select("either_mean"),
            c=colour,
            label=name,
        )

    plt.legend()
    plt.ylabel("Average cumulative invalid events")
    plt.xlabel("Generated time-step")
    # plt.xscale("log")
    fig.savefig(
        os.path.join(root_dir, "summary_statistics", "invalid_vs_generation.png"),
        dpi="figure",
    )

    return


def table_S1(root_dir):
    """
    Read each configuration file and answer:
    task, split, #members, #non-members, #shadows, canaries(n), train (n), canaries(%)
    """
    results = defaultdict(list)
    for task in ["median_survival_results", "nlines_results", "recist_results"]:
        for split in [
            "real",
            "synthetic_t0.1",
            "synthetic_t0.3",
            "synthetic_t0.5",
            "synthetic_t0.7",
            "synthetic_t0.9",
        ]:
            local_dir = os.path.join(
                root_dir, task, split, "best_model", "attack_results"
            )

            shadow_membership_mask = torch.load(
                os.path.join(local_dir, "shadow_membership_mask.pt")
            )
            train_n = len(shadow_membership_mask)

            canary_indices = torch.load(os.path.join(local_dir, "canary_indices.pt"))
            shadow_membership_mask = shadow_membership_mask[canary_indices]

            canaries_n = shadow_membership_mask.shape[0]
            shadow_models = shadow_membership_mask.shape[1]
            members = int(shadow_membership_mask.sum(1).max().numpy())
            non_members = int(~shadow_membership_mask.sum(1).max().numpy())
            canaries_percent = canaries_n / train_n * 100

            labels = torch.load(os.path.join(local_dir, "labels.pt"))
            label_percent = float(torch.mean(labels).numpy()) * 100.0

            assert len(labels) == train_n, (
                f"labels are too short {len(labels)} of {train_n}"
            )

            results["task"].append(task)
            results["split"].append(split)
            results["train_n"].append(train_n)
            results["shadow_models"].append(shadow_models)
            results["canaries_n"].append(canaries_n)
            results["members"].append(members)
            results["non_members"].append(non_members)
            results["canaries_percent"].append(canaries_percent)
            results["label_percent"].append(label_percent)

            # if os.path.exists("sample_props.json")
            # # load and check that the number of samples is the same.

    print(results)
    results = pl.DataFrame(dict(results))
    with pl.Config() as cfg:
        cfg.set_tbl_cols(-1)
        print(results.head(10))
        print(results.tail(10))


def bootstrap_ci(
    attack_scores,
    attack_membership,
    propensity_vector=None,
    level=0.95,
    metric="tpr_at_fpr_0.001",
    num_bootstraps=1000,
):
    """
    bootstrap CI by randomly resampling canaries
    """
    num_canaries = attack_scores.shape[0]
    outs = []
    for i in range(num_bootstraps):
        idx = torch.randint(0, num_canaries, (num_canaries,))
        local_attack_scores = attack_scores[idx].flatten()
        local_attack_membership = attack_membership[idx].flatten()
        local_propensity_vector = None
        if propensity_vector is not None:
            local_propensity_vector = propensity_vector[idx].flatten()

        # print(local_attack_scores.shape, local_attack_membership.shape)
        # if local_propensity_vector is not None:
        #     print(local_propensity_vector.shape)
        metrics = evaluate_attack(
            attack_scores=local_attack_scores,
            attack_membership=local_attack_membership,
            output_dir=None,
            suffix="lira_percanary_logit",
            propensity_vector=local_propensity_vector,
            print_output=False,
        )
        outs.append(metrics[metric])
    outs = torch.tensor(outs)
    a = (1 - level) / 2
    low, high = torch.quantile(outs, torch.tensor([a, 1 - a], dtype=outs.dtype))
    print(attack_scores.shape, attack_membership.shape)
    if propensity_vector is not None:
        print(propensity_vector.shape)
    metrics = evaluate_attack(
        attack_scores=attack_scores.flatten(),
        attack_membership=attack_membership.flatten(),
        output_dir=None,
        suffix="lira_percanary_logit",
        propensity_vector=propensity_vector.flatten()
        if propensity_vector is not None
        else None,
        print_output=False,
    )
    return low, high, metrics[metric]


def table_S2(root_dir):
    """
    per canary success rate
    Shapiro wilk test for normality
    """

    results = []
    for task in ["median_survival_results", "nlines_results", "recist_results"]:
        for split in [
            "real",
            "epsilon_1",
            "epsilon_8",
            "epsilon_100",
            "epsilon_300",
            "synthetic_t0.1",
            "synthetic_t0.3",
            "synthetic_t0.5",
            "synthetic_t0.7",
            "synthetic_t0.9",
        ]:
            local_dir = os.path.join(
                root_dir, task, split, "best_model", "attack_results"
            )

            shadow_membership_mask = torch.load(
                os.path.join(local_dir, "shadow_membership_mask.pt")
            )

            canary_indices = torch.load(os.path.join(local_dir, "canary_indices.pt"))
            shadow_membership_mask = shadow_membership_mask[canary_indices]

            propensity_vector = None
            if os.path.exists(os.path.join(local_dir, "propensity.pt")):
                propensity_vector = torch.load(os.path.join(local_dir, "propensity.pt"))

            canaries_n = shadow_membership_mask.shape[0]
            shadow_models = shadow_membership_mask.shape[1]

            # logit scores before attack scores
            shadow_logits = torch.load(os.path.join(local_dir, "shadow_logits.pt"))
            labels = torch.load(os.path.join(local_dir, "labels.pt"))
            print(shadow_logits.shape, labels.shape)
            logit_scores = logit_score(shadow_logits, labels.squeeze().long())
            print(logit_scores[:, :, 0].shape)
            # subset to canary indices
            logit_scores_canary = logit_scores[canary_indices]
            logit_scores_canary = logit_scores_canary[:, :, 0]

            attack_scores_lira_logit = torch.load(
                os.path.join(local_dir, "attack_scores_lira_logit.pt")
            )
            attack_membership_lira_logit = torch.load(
                os.path.join(local_dir, "attack_membership_lira_logit.pt")
            )

            # print(attack_scores_lira_logit.shape, shadow_membership_mask.shape) # 25600, [50,512]

            # overall shapiro_wilks

            # these are useless since canary scores are computed per canary, not on many differently centred gaussians
            overall_in = scipy.stats.shapiro(
                logit_scores_canary.flatten()[attack_membership_lira_logit]
            ).pvalue
            results.append((task, split, "overall_in", overall_in))
            overall_out = scipy.stats.shapiro(
                logit_scores_canary.flatten()[~attack_membership_lira_logit]
            ).pvalue
            results.append((task, split, "overall_out", overall_out))

            print(task, split, overall_in, overall_out)

            attack_scores_lira_logit = attack_scores_lira_logit.reshape(
                (canaries_n, shadow_models)
            )
            attack_membership_lira_logit = attack_membership_lira_logit.reshape(
                (canaries_n, shadow_models)
            )

            # per-canary shapiro_wilks

            for i in range(len(attack_scores_lira_logit)):
                canary_in = scipy.stats.shapiro(
                    logit_scores_canary[i].squeeze()[
                        attack_membership_lira_logit[i].squeeze()
                    ]
                ).pvalue
                results.append((task, split, "canary_in", canary_in))
                canary_out = scipy.stats.shapiro(
                    logit_scores_canary[i].squeeze()[
                        ~attack_membership_lira_logit[i].squeeze()
                    ]
                ).pvalue
                results.append((task, split, "canary_out", canary_out))

            # print(np.asarray(canaries_in).reshape(-1))
            # print(np.asarray(canaries_out).reshape(-1))

            # per canary LiRA
            tpr_at_01_fpr = []
            for i in range(len(attack_scores_lira_logit)):
                """
                """
                metrics = evaluate_attack(
                    attack_scores=attack_scores_lira_logit[i],
                    attack_membership=attack_membership_lira_logit[i],
                    output_dir=None,
                    suffix="lira_percanary_logit",
                )
                tpr_at_01_fpr.append(metrics["tpr_at_fpr_0.001"])

            # bootstrap confidence intervals
            print("**" * 50)
            print(attack_scores_lira_logit.shape, attack_membership_lira_logit.shape)
            if propensity_vector is not None:
                propensity_vector = propensity_vector[canary_indices]
                print(propensity_vector.shape)
            lower, upper, point = bootstrap_ci(
                attack_scores_lira_logit,
                attack_membership_lira_logit,
                propensity_vector=propensity_vector,
                level=0.95,
                metric="tpr_at_fpr_0.001",
            )

            results.append(
                (task, split, "95%CI", f"{point:.5f} [{lower:.5f},{upper:.5f}]")
            )

            mean_tpr = np.mean(tpr_at_01_fpr)
            results.append((task, split, "mean tpr@0.1%FPR", float(mean_tpr)))
            std_tpr = np.std(tpr_at_01_fpr)
            results.append((task, split, "std tpr@0.1%FPR", float(std_tpr)))
            results.append(
                (
                    task,
                    split,
                    "mean $\pm$ std tpr@0.1%FPR",
                    f"{mean_tpr:.3f} $\pm$ {std_tpr:.3f}",
                )
            )
            median_tpr = np.median(tpr_at_01_fpr)
            results.append((task, split, "median tpr@0.1%FPR", float(median_tpr)))
            print(mean_tpr, std_tpr, median_tpr)

    tasks, splits, columns, values = zip(*results)

    pvalues = [
        val
        for col, val in zip(columns, values)
        if any([col.endswith(j) for j in ["_in", "out"]])
    ]

    # flatten all p_values    statsmodels.stats.multitest.multipletests
    reject, pvals_corrected, _, _ = statsmodels.stats.multitest.multipletests(
        pvalues, alpha=0.05, method="holm"
    )

    pvals_corrected = pvals_corrected.tolist()

    values_completed = []
    for col, val in zip(columns, values):
        if any([col.endswith(j) for j in ["_in", "out"]]):
            values_completed.append(pvals_corrected.pop(0))
        else:
            values_completed.append(val)

    assert len(values_completed) == len(columns), (
        f"len values_completed: {len(values_completed)} len values:{len(values)}"
    )
    assert len(pvals_corrected) == 0, "remaining pvals_corrected"

    # loop through and do significance counts seperately?

    results = {
        "task": tasks,
        "split": splits,
        "column": columns,
        "value": values_completed,
    }

    print("results", results)
    results = pl.DataFrame(dict(results), schema_overrides={"value": pl.Object})
    canary_df = results.filter(pl.col("column").str.contains("canary"))

    canary_df_values = canary_df.select("value").to_series().to_list()
    canary_df_values = pl.Series(
        name="value", values=[float(v) for v in canary_df_values]
    )
    canary_df = canary_df.select(["task", "split", "column"]).with_columns(
        canary_df_values.cast(pl.Float32)
    )

    print("canary", canary_df)

    canary_df = canary_df.with_columns(pl.col("value").le(0.05))
    canary_df = canary_df.group_by(
        ["task", "split", "column"]
    ).mean()  # fraction that exceed the null after multiple hypothesis testing
    print("canary after", canary_df)

    results = results.filter(~pl.col("column").str.contains("canary")).pivot(
        "column", index=["task", "split"], values="value"
    )
    canary_df = canary_df.pivot("column", index=["task", "split"], values="value")

    print("pivot results", results)

    results = results.join(canary_df, on=["task", "split"], how="full", coalesce=True)

    print("results after", results)
    results = results.sort(by=["task", "split"])

    with pl.Config(fmt_str_lengths=1000, tbl_width_chars=1000) as cfg:
        cfg.set_tbl_cols(-1)
        select_cols = [
            "task",
            "split",
            "95%CI",
            "canary_in",
            "canary_out",
            "mean $\pm$ std tpr@0.1%FPR",
        ]
        print(results.select(select_cols).head(10))
        print(results.select(select_cols).head(20).tail(10))
        print(results.select(select_cols).tail(10))
    raise


def table_S3(root_dir):
    """
    Read each configuration file and answer:
    task, split, train_n, embedding_dim, trainable_params
    """
    results = defaultdict(list)
    for task in ["median_survival_results", "nlines_results", "recist_results"]:
        for split in [
            "real",
            "epsilon_1",
            "epsilon_8",
            "epsilon_100",
            "epsilon_300",
            "synthetic_t0.1",
            "synthetic_t0.3",
            "synthetic_t0.5",
            "synthetic_t0.7",
            "synthetic_t0.9",
        ]:
            local_dir = os.path.join(
                root_dir, task, split, "best_model", "attack_results"
            )

            shadow_membership_mask = torch.load(
                os.path.join(local_dir, "shadow_membership_mask.pt")
            )
            train_n = len(shadow_membership_mask)

            # load the config
            cfg = OmegaConf.load(
                os.path.join(os.path.dirname(local_dir), "config.yaml")
            )
            print(cfg)
            embedding_model = cfg.model.embedding_model_name
            param_counts = {
                "sentence-transformers/all-MiniLM-L6-v2": 384,
                "sentence-transformers/all-mpnet-base-v2": 768,
                "sentence-transformers/paraphrase-MiniLM-L6-v2": 384,
                "sentence-transformers/all-distilroberta-v1": 768,
                "BAAI/bge-small-en-v1.5": 384,
                "BAAI/bge-base-en-v1.5": 768,
                "FremyCompany/BioLORD-2023": 768,
                "thomas-sounack/BioClinical-ModernBERT-base": 768,
            }
            dimensionality = param_counts[embedding_model]
            model_size = (
                dimensionality * cfg.model.hidden_dim + cfg.model.hidden_dim * 2
            )

            results["task"].append(task)
            results["split"].append(split)
            results["train_n"].append(train_n)
            results["dimensionality"].append(dimensionality)
            results["model_size"].append(model_size)

            # add dropout?
            # add num epochs?

    print(results)
    results = pl.DataFrame(dict(results))
    with pl.Config() as cfg:
        cfg.set_tbl_cols(-1)
        print(results.head(10))
        print(results.head(20).tail(10))
        print(results.tail(10))

    raise


if __name__ == "__main__":
    import sys

    root_dir = sys.argv[1]
    experiment_checklist(root_dir)

    # reviewer requests

    # figure_S1(root_dir, "median_survival_results")
    # figure_S1(root_dir, "recist_results")
    # figure_S1(root_dir, "nlines_results")
    # figure_S3(root_dir)
    # figure_S2(root_dir)
    # table_S1(root_dir)
    # table_S2(root_dir)
    # table_S3(root_dir)

    # Main paper

    # table_1(root_dir)
    table_2(root_dir, "median_survival_results")
    # table_2(root_dir, "nlines_results")
    # table_2(root_dir, "recist_results")
    table_3(root_dir)

    # table_4(root_dir)
    figure_4(root_dir)
    figure_5(root_dir, "median_survival_results")
    figure_5(root_dir, "nlines_results")
    figure_5(root_dir, "recist_results")

    figure_5_joined(
        root_dir, ["median_survival_results", "nlines_results", "recist_results"]
    )

    figure_6_joined(
        root_dir,
    )

    table_5(root_dir)

    figure_6_joined(root_dir)
    table_6(root_dir)
    make_legend(root_dir)
