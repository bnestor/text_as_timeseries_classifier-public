import polars as pl
from tqdm import tqdm
from io import StringIO
import os
import torch
import numpy as np
import scipy.stats
from typing import Optional, Tuple


def convert_parquet_to_text(filepath: str, filter_col: str = None) -> None:
    """
    Read a parquet file to a dataframe, then preprocess it in to a text format per patient. Save these in a child folder called "text"
    """
    df = pl.read_parquet(filepath)

    if filter_col is not None:
        subject_ids = (
            df.filter(pl.col("code").str.contains(filter_col))
            .select(pl.col("subject_id"))
            .to_series()
            .to_list()
        )
    else:
        subject_ids = df.select(pl.col("subject_id")).to_series().to_list()
    subject_ids = list(set(subject_ids))

    for subject_id in tqdm(subject_ids, desc="saving text for subjects"):
        filtered_df = df.filter(pl.col("subject_id").eq(subject_id))

        static_df = filtered_df.filter(pl.col("time").is_null()).drop("time")
        static_df = static_df.with_columns(
            # when code and numeric_value are not null, concatenate them with a period. This will help the model learn the relationship between codes and numeric values, and also help the model learn to pay attention to numeric values when they are present.
            pl.when(
                pl.col("code").is_not_null() & pl.col("numeric_value").is_not_null()
            )
            .then(pl.col("code") + "==" + pl.col("numeric_value").cast(pl.Utf8))
            .otherwise(pl.col("code").cast(pl.Utf8))
            .alias("description")
        ).select("description")
        description = " ".join(static_df.select("description").to_series().to_list())

        # keep only code, numeric_value, and time columns for the timeseries data
        filtered_df = filtered_df.select(["time", "code", "numeric_value"])

        # replace commas in code:
        filtered_df = filtered_df.with_columns(pl.col("code").str.replace(",", ""))

        # if len(filtered_df) > self.max_rows:
        #     filtered_df = filtered_df.sample(
        #         self.max_rows, with_replacement=False
        #     ).sort("time")
        # else:
        filtered_df = filtered_df.sort("time")

        timeseries_df = filtered_df.filter(pl.col("time").is_not_null())

        # substitute all columns with commmas
        timeseries_df = timeseries_df.with_columns(
            pl.col("code").str.replace(", ", " ").str.replace(",", "")
        )
        try:
            timeseries_df = timeseries_df.with_columns(
                pl.col("numeric_value").str.replace(", ", " ").str.replace(",", "")
            )
        except ValueError:
            pass

        # # convert the timeseries dataframe to a csv
        with StringIO() as fileobject:
            # ordered slice
            # len(timeseries_df)
            # if len(timeseries_df) > self.max_rows:
            #     timeseries_df = timeseries_df.slice(0, self.max_rows)
            # else:
            #     timeseries_df = timeseries_df
            timeseries_df.write_csv(fileobject)

            table = "<event>" + fileobject.getvalue() + "</event>"

            description + " " + table

        # write combined data to csv
        out_name = os.path.join(os.path.dirname(filepath), "text", f"{subject_id}.txt")
        os.makedirs(os.path.dirname(out_name), exist_ok=True)
        with open(out_name, "w+") as f:
            f.writelines(description + " " + table)


def in_out_split_noisy(
    clean_train_ys: list,
    seed: int,
    num_shadow: int,
    num_canaries: int,
    fixed_halves: Optional[bool] = None,
) -> Tuple[list, list, list]:
    """
    from https://github.com/yunpeng-zhao/syndata-privacy/blob/main/src/LiRA/utils.py
    """
    # Everything from here on depends on the seed
    # All indices are relative to the full raw training set
    # All index arrays (except label noise order) are stored sorted in increasing order
    rng = np.random.default_rng(seed=seed)

    num_raw_train_samples = len(clean_train_ys)
    num_classes = 10
    clean_train_ys = torch.from_numpy(np.array(clean_train_ys))

    # 1) IN-OUT splits
    rng_splits_target, rng_splits_shadow, rng = rng.spawn(3)
    # Currently, we are not using any target models. However, keep rng for compatibility if we need them later.
    del rng_splits_target
    # This ensures that every sample is IN in exactly half of all shadow models if all samples were varied.
    # Calculate splits for all training samples, s.t. the membership is independent of the number of canaries
    # If the number of shadow models changes, then everything changes either way
    assert num_shadow % 2 == 0
    shadow_in_indices_t = np.argsort(
        rng_splits_shadow.uniform(size=(num_shadow, num_raw_train_samples)), axis=0
    )[: num_shadow // 2].T
    raw_shadow_in_indices = []
    for shadow_idx in range(num_shadow):
        raw_shadow_in_indices.append(
            torch.from_numpy(
                np.argwhere(np.any(shadow_in_indices_t == shadow_idx, axis=1)).flatten()
            )
        )
    rng_splits_half, rng_splits_shadow = rng_splits_shadow.spawn(
        2
    )  # used later for fixed splits for validation
    del rng_splits_shadow

    # 2) Canary indices
    rng_canaries, rng = rng.spawn(2)
    canary_order = rng_canaries.permutation(num_raw_train_samples)
    del rng_canaries

    # Calculate proper IN indices depending on setting
    shadow_in_indices = []
    # Normal case; all non-canary samples are always IN
    canary_mask = torch.zeros(num_raw_train_samples, dtype=torch.bool)
    canary_mask[canary_order[:num_canaries]] = True

    if fixed_halves is None:
        for shadow_idx in range(num_shadow):
            current_in_mask = torch.zeros(num_raw_train_samples, dtype=torch.bool)
            current_in_mask[raw_shadow_in_indices[shadow_idx]] = True
            current_in_mask[~canary_mask] = True
            shadow_in_indices.append(torch.argwhere(current_in_mask).flatten())
    else:
        # Special case to validate the setting
        # Always only use half of CIFAR10, but either vary by shadow model, or use a fixed half of non-canaries
        if not fixed_halves:
            # Raw shadow indices are already half of the full training data
            shadow_in_indices = raw_shadow_in_indices
        else:
            # Need to calculate a fixed half of non-canaries
            canary_mask = torch.zeros(num_raw_train_samples, dtype=torch.bool)
            canary_mask[canary_order[:num_canaries]] = True
            fixed_membership_full = torch.from_numpy(
                rng_splits_half.random(num_raw_train_samples) < 0.5
            )
            for shadow_idx in range(num_shadow):
                current_in_mask = torch.zeros(num_raw_train_samples, dtype=torch.bool)
                # IN: IN canaries and fixed non-canaries
                current_in_mask[raw_shadow_in_indices[shadow_idx]] = True
                current_in_mask[~canary_mask] = False
                current_in_mask[(~canary_mask) & fixed_membership_full] = True
                shadow_in_indices.append(torch.argwhere(current_in_mask).flatten())
    del rng_splits_half

    # 3) Canary transforms
    rng_canary_transforms, rng = rng.spawn(2)
    # 3.1) Noisy labels for all samples
    rng_noise, rng_canary_transforms = rng_canary_transforms.spawn(2)
    label_changes = torch.from_numpy(
        rng_noise.integers(num_classes - 1, size=num_raw_train_samples)
    )
    noisy_labels = torch.where(
        label_changes < clean_train_ys, label_changes, label_changes + 1
    )
    del rng_noise

    del rng

    noisy_targets = clean_train_ys.clone()
    canary_indices = canary_order[:num_canaries]
    noisy_targets[canary_indices] = noisy_labels[canary_indices]

    noisy_targets = list(noisy_targets.cpu().numpy())
    shadow_in_indices = [_.cpu().numpy() for _ in shadow_in_indices]

    return noisy_targets, shadow_in_indices, canary_indices


def roc_analysis_from_gaussian_samplestats(
    mean_in: np.ndarray,
    mean_out: np.ndarray,
    std_in: np.ndarray,
    std_out: np.ndarray,
    N_in: int,
    N_out: int,
    resolution: int = 10_000,
    log_scale: bool = False,
    compute_roc_curves: bool = False,
    eps: float = 1e-10,
    verbose: bool = True,
):
    """
    https://github.com/moritzknolle/leakoscope/blob/main/src/privacy_utils/common.py

    Computes per-record LR-MIA AUCs and optional ROC curves using the analytical binormal model.

    Assumes that in-training and out-of-training score distributions are Gaussian and computes
    AUCs via the closed-form solution. Standard errors are estimated using the method of
    Hanley and McNeil (1982).

    Args:
        mean_in: A numpy array of shape (n_samples,) with the mean score for each record when in the training set.
        mean_out: A numpy array of shape (n_samples,) with the mean score for each record when out of the training set.
        std_in: A numpy array of shape (n_samples,) with the std of scores for each record when in the training set.
        std_out: A numpy array of shape (n_samples,) with the std of scores for each record when out of the training set.
        N_in: The number of target models in which the record was a member.
        N_out: The number of target models in which the record was a non-member.
        resolution: The number of points used to discretize the ROC curve.
        log_scale: If True, uses a log-spaced grid for FPR values (useful for low-FPR regime plots).
        compute_roc_curves: If True, computes per-record ROC curves in addition to AUCs.
        eps: Small constant added to standard deviations and used for clipping to avoid numerical instabilities.
        verbose: If True, prints summary statistics of AUCs and standard errors.

    Returns:
        fprs: A numpy array of FPR values (or None if compute_roc_curves is False).
        tprs: A numpy array of TPR values (or None if compute_roc_curves is False).
        aucs: A numpy array of shape (n_samples,) containing the per-record AUC scores.
        se_aucs: A numpy array of shape (n_samples,) containing the standard error of each AUC.
    """
    # average over augmentations if present
    if len(mean_in.shape) == 2:
        mean_in = np.mean(mean_in, axis=1)
        mean_out = np.mean(mean_out, axis=1)
        std_in = np.mean(std_in, axis=1)
        std_out = np.mean(std_out, axis=1)
    std_in += eps  # add small epsilon to avoid division by zero
    a = (mean_in - mean_out) / std_in
    b = std_out / std_in
    a = a[None, :]
    b = b[None, :]
    if log_scale:
        fprs = np.logspace(-5, 0, resolution)[:, None]
    else:
        fprs = np.linspace(0, 1.0, resolution)[:, None]
    if len(a.shape) == 3:
        fprs = fprs[..., None]
    if compute_roc_curves:
        tprs = scipy.stats.norm.cdf(
            a + b * scipy.stats.norm.ppf(fprs)
        )  # analytical solution for the binormal ROC curve
        fprs = np.repeat(
            fprs, tprs.shape[1], axis=1
        ).squeeze()  # repeat fprs to match tprs shape (resolution, n_samples)
    else:
        tprs, fprs = None, None
    aucs = scipy.stats.norm.cdf(
        (mean_in - mean_out) / np.sqrt(std_out**2 + std_in**2)
    )  # analytical solution for the the AUC
    aucs = np.clip(
        aucs, 0.5, 1 - eps
    )  # subtract small epsilon to improve numerical stability
    q_0 = aucs / (2 - aucs)
    q_1 = 2 * aucs**2 / (1 + aucs)
    # standard error of the AUC in the binormal setting (see Hanley and McNeil, 1982)
    se_aucs = np.sqrt(
        (
            aucs * (1 - aucs)
            + (N_in - 1) * (q_0 - aucs**2)
            + (N_out - 1) * (q_1 - aucs**2)
        )
        / (N_in * N_out)
    )
    if verbose:
        print(
            f"... Standard Error Summary: SE(AUC) min: {np.min(se_aucs):.3g}, max={np.max(se_aucs):.3g}"
        )
        print(
            f"... AUC Distribution Summary: mu={np.mean(aucs):.3g}, std={np.std(aucs):.3g}, min={np.min(aucs):.3g}, max={np.max(aucs):.3g}, 90%ile={np.percentile(aucs, 90):.3g}, 95%ile={np.percentile(aucs, 95):.3g}, 99%ile={np.percentile(aucs, 99):.3g}"
        )
    if np.count_nonzero(np.isnan(aucs)) != 0:
        problem_records = np.where(np.isnan(aucs))[0]
        print(
            "... overview of records (and their values) causing numerical instabilities for AUC computation:"
        )
        print(f"mean_in: {mean_in[problem_records]}")
        print(f"mean_out: {mean_out[problem_records]}")
        print(f"std_in: {std_in[problem_records]}")
        print(f"std_out: {std_out[problem_records]}")
    if np.count_nonzero(np.isnan(se_aucs)) != 0:
        problem_records = np.where(np.isnan(se_aucs))[0]
        print(
            "... overview of records (and their values) causing numerical instabilities for SE(AUC) computation:"
        )
        print(f"aucs: {aucs[problem_records]}")
    assert np.count_nonzero(np.isnan(aucs)) == 0, (
        f"Found {np.count_nonzero(np.isnan(aucs))} NaN in AUCs: {aucs}, mean={np.nanmean(aucs)}, std={np.nanstd(aucs)}, min={np.nanmin(aucs)}, max={np.nanmax(aucs)}"
    )
    return fprs, tprs, aucs, se_aucs
