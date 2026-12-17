"""
make_prop_score.py
"""

import numpy as np
import sklearn.metrics
import sklearn.linear_model
import polars as pl

import os
import hydra
from omegaconf import DictConfig, OmegaConf
import json
import random

from src.classifier import MEDSClassifcationDataset, load_data
from sentence_transformers import SentenceTransformer


def overlap_check(p_real, p_synthetic, alpha=0.05):
    """
    Check if the overlap assumption holds (Assumption 4.3)
    """
    groups = {"P_real": np.asarray(p_real), "P_synthetic": np.asarray(p_synthetic)}
    eta_grid = np.linspace(0.001, 0.499, 499)
    # eta_grid = np.logspace(-6, -1, 5)
    viol = {
        g: np.asarray([np.mean((v <= e) | (v >= 1 - e)) for e in eta_grid])
        for g, v in groups.items()
    }

    # find max feasible eta
    worst = np.maximum(viol["P_real"], viol["P_synthetic"])
    feasible = np.where(worst == 0)[0]
    eta_star = eta_grid[feasible[-1]] if len(feasible) else 0.0

    print(f"{'eta':6} | {'P_real tails':>10} | {'P_synthetic tails':>10} | feasible?")
    for e, v0, v1 in zip(eta_grid, viol["P_real"], viol["P_synthetic"]):
        flag = "yes" if max(v0, v1) == 0 else ""
        # if e in eta_grid
        print(f"{e:6.4f} | {v0:10.4f} | {v1:10.4f} | {flag}")

    print("Max eta with no violations:", eta_star)

    return eta_star, viol


@hydra.main(config_path="../configs", config_name="IPW_config", version_base=None)
def main(cfg: DictConfig):
    """
    Make inverse propensity score weights

    """

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # # Setup output directories
    # base_output_dir = pathlib.Path(cfg.task.output_dir)
    # shadow_models_dir = base_output_dir / "shadow_models"
    # attack_results_dir = base_output_dir / "attack_results"

    print(OmegaConf.to_yaml(cfg))

    # Load training data
    print("\n[1/5] Loading data...")
    real_data = load_data(cfg.data.real_data_path)
    synthetic_data = load_data(cfg.data.train_data_path)

    # debug subsample
    # real_data = real_data.sample(n=500)
    # synthetic_data = synthetic_data.sample(n=500)

    # concatenate the two datasets
    training_data = pl.concat((real_data, synthetic_data), how="vertical_relaxed")

    # Create base dataset (we'll subset this for each shadow model)
    embedding_model = SentenceTransformer(
        cfg.model.embedding_model_name, model_kwargs={"torch_dtype": "float16"}
    )

    full_dataset = MEDSClassifcationDataset(
        sequences=list(
            zip(
                training_data["patient_id"].to_list(),
                training_data["sequence"].to_list(),
            )
        ),
        embedding_model=embedding_model,
        setting=cfg.task.get("setting", "static"),
        padding=cfg.model.get("padding", None),
        max_sequence_length=cfg.model.get("max_sequence_length", 128),
    )
    full_dataset.extract_labels(cfg.task, truncate_ragged_lines=True)

    real_labels = np.asarray(
        [
            0.0 if pid in real_data["patient_id"].to_list() else 1.0
            for pid in full_dataset.patient_ids
        ]
    )

    # Create a copy of the dataset for the shadow model

    dataset_size = len(full_dataset)

    print(f"Dataset size: {dataset_size}")

    # pooling
    if cfg.model.pooling == "mean":
        pooled = [
            np.mean(sample, axis=0).reshape(1, -1) for sample in full_dataset.sequences
        ]
    elif cfg.model.pooling == "max":
        pooled = [
            np.mean(sample, axis=0).reshape(1, -1) for sample in full_dataset.sequences
        ]
    elif cfg.model.pooling == "first":
        pooled = [sample[0, :].reshape(1, -1) for sample in full_dataset.sequences]
    else:
        raise NotImplementedError

    X = np.concatenate(pooled, axis=0)
    # print(X.shape, np.asarray(full_dataset.labels).reshape(-1,1).shape)
    # X = np.concatenate((X, np.asarray(full_dataset.labels).reshape(-1,1)), axis=1)
    y = real_labels

    # old
    # model = sklearn.linear_model.LogisticRegression(class_weight="balanced", C=0.001, ) # l1_ratio=0.3, solver="saga")
    # model = sklearn.linear_model.LogisticRegressionCV(cv=5, l1_ratios=(0,), scoring="neg_log_loss",class_weight="balanced",)
    # model.fit(X, y)
    # logits = model.predict_proba(X)[:, 1]

    # cross fitting
    indices = [0] * (len(real_labels) // 2) + [1] * (len(real_labels) // 2)
    if len(indices) != len(y):
        indices.append(1)
    random.shuffle(indices)
    indices = np.asarray(indices)
    assert len(indices) == len(y)

    logits = np.zeros_like(real_labels)
    for i in [0, 1]:
        model = sklearn.linear_model.LogisticRegression(
            class_weight="balanced",
            C=0.01,
        )  # l1_ratio=0.3, solver="saga")
        print(X[np.where(indices == i)].shape, y[np.where(indices == i)].shape)
        model.fit(X[np.where(indices == i)], y[np.where(indices == i)])
        temp = model.predict_proba(X[np.where(indices != i)])
        logits[np.where(indices != i)] = temp[:, 1]

    auroc = sklearn.metrics.roc_auc_score(y, logits)

    overlap_check(
        logits[np.where(real_labels == 0)], logits[np.where(real_labels == 1)]
    )

    # select the logits for just the synthetic samples
    ps = logits[np.where(real_labels == 1)]
    # ps = np.clip(ps, 0.001,1.0-0.001)
    # ps = (1.0-ps)/ps

    smds_before = []
    smds_after = []
    for feature in range(X.shape[1]):
        mean_real = np.mean(X[np.where(real_labels == 0)][:, feature])  # unweighted
        mean_before = np.mean(X[np.where(real_labels == 1)][:, feature])  # unweighted
        mean_after = np.sum(X[np.where(real_labels == 1)][:, feature] * ps) / np.sum(
            ps
        )  # ps weighted

        std_real = np.std(X[np.where(real_labels == 0)][:, feature])  # unweighted
        std_before = np.std(X[np.where(real_labels == 1)][:, feature])  # unweighted
        std_after = np.sqrt(
            np.sum(((X[np.where(real_labels == 1)][:, feature] - mean_after) ** 2) * ps)
            / (np.sum(ps) - 1)
        )

        len_syn = len(X[np.where(real_labels == 1)])
        len_real = len(X[np.where(real_labels == 0)])
        smd_before = (mean_before - mean_real) / np.sqrt(
            ((len_syn - 1) * (std_before**2) + (len_real - 1) * (std_real**2))
            / (len_real + len_syn - 2)
        )
        smd_after = (mean_after - mean_real) / np.sqrt(
            ((len_syn - 1) * (std_after**2) + (len_real - 1) * (std_real**2))
            / (len_real + len_syn - 2)
        )
        smds_before.append(smd_before)
        smds_after.append(smd_after)

    # zip with the labels
    keys = [i for i, j in zip(full_dataset.patient_ids, real_labels) if j == 1]
    assert len(keys) == len(ps)
    weight_dict = {k: p for k, p in zip(keys, ps.tolist())}

    n_eff = np.sum(ps) ** 2 / np.sum(ps * ps)
    weight_dict["n_eff"] = float(n_eff)
    weight_dict["n_actual"] = len(ps)

    print(weight_dict)

    print(
        "SMD before (mean): ",
        np.mean(np.abs(smds_before)),
        "(max):",
        np.max(np.abs(smds_before)),
        "(>0.1)",
        np.sum(np.asarray(smds_before) > 0.1),
        "90th percentile:",
        np.quantile(smds_before, 0.90),
    )
    print(
        "SMD after (mean): ",
        np.mean(np.abs(smds_after)),
        "(max):",
        np.max(np.abs(smds_after)),
        "(>0.1)",
        np.sum(np.asarray(smds_after) > 0.1),
        "90th percentile:",
        np.quantile(smds_after, 0.90),
    )

    print("num greater than 1: ", np.sum(ps >= 1), "of", len(ps))

    print("AUROC of propensity score:", auroc)

    with open(os.path.join(cfg.task.output_dir, "sample_props.json"), "w+") as f:
        json.dump(weight_dict, f)


if __name__ == "__main__":
    main()
