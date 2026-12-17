"""
LiRA.py

LiRA attack experiment
https://github.com/ethz-spylab/misleading-privacy-evals/blob/main/src/attack_util.py
https://github.com/yunpeng-zhao/syndata-privacy

"""

import torch
import numpy as np
import sklearn.metrics
import polars as pl

import os
import pathlib
from typing import Dict, Tuple, Optional
import hydra
from omegaconf import DictConfig, OmegaConf
from copy import deepcopy
from tqdm import tqdm
import json

from src.classifier import MEDSClassifcationDataset, load_data
from src.classifier import classifier
from src.attack_util import hinge_score, logit_score, lira_attack_loo
from sentence_transformers import SentenceTransformer


def create_shadow_membership_with_canaries(
    dataset_size: int, num_shadow: int, num_canaries: int, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create membership masks for shadow models and select canaries.

    CONSTRAINTS:
    - Each canary appears in exactly num_shadow // 2 models
    - Each shadow model contains exactly dataset_size // 2 samples

    Returns:
        membership_mask: (dataset_size, num_shadow) boolean tensor
        canary_mask: (dataset_size,) boolean tensor indicating which samples are canaries
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    membership_mask = torch.zeros(dataset_size, num_shadow, dtype=torch.bool)

    # First, randomly select which samples will be canaries
    canary_mask = torch.zeros(dataset_size, dtype=torch.bool)
    canary_indices = torch.randperm(dataset_size)[:num_canaries]
    canary_mask[canary_indices] = True

    # For canaries: ensure each appears in exactly num_shadow // 2 models
    num_shadow_per_canary = num_shadow // 2
    for canary_idx in canary_indices:
        # Randomly select exactly num_shadow // 2 models to include this canary
        shadow_indices = torch.randperm(num_shadow)[:num_shadow_per_canary]
        membership_mask[canary_idx, shadow_indices] = True

    # Now fill each shadow model to exactly dataset_size // 2 samples
    non_canary_indices = torch.where(~canary_mask)[0]
    num_non_canaries = len(non_canary_indices)
    target_samples_per_model = dataset_size // 2

    for shadow_idx in range(num_shadow):
        # Count how many canaries are already in this shadow model
        num_canaries_in_model = membership_mask[canary_indices, shadow_idx].sum().item()

        # Need to add this many non-canaries to reach exactly 50%
        num_non_canaries_needed = target_samples_per_model - num_canaries_in_model

        assert num_non_canaries_needed >= 0, (
            f"Shadow model {shadow_idx} already has too many canaries!"
        )
        assert num_non_canaries_needed <= num_non_canaries, (
            f"Not enough non-canaries available for shadow model {shadow_idx}!"
        )

        # Randomly select non-canaries for this shadow model
        selected_non_canaries = non_canary_indices[
            torch.randperm(num_non_canaries)[:num_non_canaries_needed]
        ]
        membership_mask[selected_non_canaries, shadow_idx] = True

    # Verify constraints
    # 1. Each shadow model has exactly dataset_size // 2 samples
    samples_per_model = membership_mask.sum(dim=0)
    assert torch.all(samples_per_model == target_samples_per_model), (
        f"Shadow models don't all have exactly {target_samples_per_model} samples! Got: {samples_per_model}"
    )

    # 2. Each canary appears in exactly num_shadow // 2 models
    canary_appearances = membership_mask[canary_indices].sum(dim=1)
    assert torch.all(canary_appearances == num_shadow_per_canary), (
        f"Canaries don't all appear in exactly {num_shadow_per_canary} models! Got: {canary_appearances}"
    )

    print("✓ Created membership masks with constraints satisfied:")
    print(
        f"  - Each of {num_shadow} shadow models has exactly {target_samples_per_model} samples"
    )
    print(
        f"  - Each of {num_canaries} canaries appears in exactly {num_shadow_per_canary} models"
    )

    return membership_mask, canary_mask


def evaluate_attack(
    attack_scores: torch.Tensor,
    attack_membership: torch.Tensor,
    output_dir: Optional[pathlib.Path] = None,
    suffix: str = "",
    propensity_vector: Optional[torch.Tensor] = None,
    print_output=True,
) -> Dict[str, float]:
    """
    Evaluate membership inference attack performance.

    Returns:
        Dictionary of attack metrics
    """
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    correction_weight = None
    if propensity_vector is not None:
        # where attack_membership is one, multiply by 1 minus the propensity to be synthetic, else multiply by the propensity to be synthetic score
        correction_weight = ((1 - propensity_vector) / propensity_vector).numpy()

    # Save scores and membership
    if output_dir is not None:
        torch.save(attack_scores, output_dir / f"attack_scores_{suffix}.pt")
        torch.save(attack_membership, output_dir / f"attack_membership_{suffix}.pt")

    # Calculate metrics
    fpr, tpr, _ = sklearn.metrics.roc_curve(
        y_true=attack_membership.int().numpy(),
        y_score=attack_scores.numpy(),
        sample_weight=correction_weight,
    )

    metrics = {}
    target_fprs = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]

    for target_fpr in target_fprs:
        tpr_at_fpr = tpr[fpr <= target_fpr][-1] if any(fpr <= target_fpr) else 0.0
        metrics[f"tpr_at_fpr_{target_fpr}"] = tpr_at_fpr
        if print_output:
            print(f"TPR at FPR {target_fpr * 100}%: {tpr_at_fpr * 100:.4f}%")

    # Attack accuracy
    threshold = torch.median(attack_scores).item()
    pred_membership = attack_scores > threshold
    accuracy = torch.mean(
        (pred_membership == attack_membership).float()
    ).item()  # not propensity corrected
    metrics["accuracy"] = accuracy
    if print_output:
        print(f"Attack accuracy: {accuracy:.4f}")

    # AUC
    auc = sklearn.metrics.roc_auc_score(
        attack_membership.int().numpy(),
        attack_scores.numpy(),
        sample_weight=correction_weight,
    )
    metrics["auc"] = auc
    if print_output:
        print(f"AUC: {auc:.4f}")

    return metrics


@hydra.main(config_path="../configs", config_name="lira_config", version_base=None)
def main(cfg: DictConfig):
    """
    Main LiRA attack experiment.

    Workflow:
    1. Load data and create shadow membership masks and canaries
    2. Train shadow models on different data subsets
    3. Collect predictions from all shadow models
    4. Run LiRA attack
    5. Evaluate attack performance
    """
    print("=" * 80)
    print("LiRA Attack Experiment")
    print("=" * 80)
    print(OmegaConf.to_yaml(cfg))

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup output directories
    base_output_dir = pathlib.Path(cfg.task.output_dir)
    shadow_models_dir = base_output_dir / "shadow_models"
    attack_results_dir = base_output_dir / "attack_results"

    # Load training data
    print("\n[1/5] Loading data...")
    training_data = load_data(cfg.data.train_data_path)
    # validation_data = load_data(cfg.data.validation_data_path)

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

    # Create a copy of the dataset for the shadow model
    shadow_dataset = deepcopy(full_dataset)

    dataset_size = len(full_dataset)

    print(f"Dataset size: {dataset_size}")
    print(f"Number of shadow models: {cfg.lira.num_shadow_models}")
    print(f"Number of canaries: {cfg.lira.num_canaries}")

    # Create shadow membership masks and canary mask
    print("\n[2/5] Creating shadow membership masks and canaries...")
    # shadow_membership_mask = create_shadow_membership_masks(
    #     dataset_size, num_shadow, seed=cfg.get("seed", 42)
    # )

    # canary_mask = create_canaries(dataset_size, num_canaries, seed=cfg.get("seed", 42))
    # canary_indices = torch.where(canary_mask)[0]

    if os.path.exists(attack_results_dir / "shadow_membership_mask.pt"):
        shadow_membership_mask = torch.load(
            attack_results_dir / "shadow_membership_mask.pt"
        )
        canary_indices = torch.load(attack_results_dir / "canary_indices.pt")
        label_check = torch.load(attack_results_dir / "labels.pt")

        assert torch.allclose(torch.tensor(full_dataset.labels), label_check)

        canary_mask = torch.zeros(len(shadow_membership_mask), dtype=torch.bool)
        canary_mask[canary_indices] = True

    else:
        os.makedirs(attack_results_dir, exist_ok=True)
        with open(attack_results_dir / "label_order.json", "w+") as f:
            json.dump(full_dataset.patient_ids, f)
        # new experiment
        shadow_membership_mask, canary_mask = create_shadow_membership_with_canaries(
            dataset_size,
            cfg.lira.num_shadow_models,
            cfg.lira.num_canaries,
            seed=cfg.get("seed", 42),
        )

        # assert that all shadow models have half of the data
        assert torch.allclose(
            shadow_membership_mask.float().mean(axis=0),
            torch.ones(cfg.lira.num_shadow_models) * 0.5,
            rtol=1e-2,
            atol=1e-2,
        )

        canary_indices = torch.where(canary_mask)[0]
        # assert that all canaries are in exactly half of the models
        assert torch.allclose(
            shadow_membership_mask[canary_indices, :].float().mean(axis=1),
            torch.ones(cfg.lira.num_canaries) * 0.5,
        )

        # Save metadata
        attack_results_dir.mkdir(parents=True, exist_ok=True)
        assert not (os.path.exists(attack_results_dir / "shadow_membership_mask.pt")), (
            f"An experiment has already been run in {attack_results_dir}"
        )
        torch.save(
            shadow_membership_mask, attack_results_dir / "shadow_membership_mask.pt"
        )
        torch.save(canary_indices, attack_results_dir / "canary_indices.pt")
        torch.save(torch.tensor(full_dataset.labels), attack_results_dir / "labels.pt")

    print("label imbalance", torch.tensor(full_dataset.labels).mean())

    # Train shadow models
    print("\n[3/5] Training shadow models...")
    for shadow_idx in tqdm(range(cfg.lira.num_shadow_models), desc="Shadow models"):
        model_output_dir = shadow_models_dir / f"shadow_{shadow_idx}"
        model_path = model_output_dir / "best_model.pt"

        # Skip if already trained
        if model_path.exists():
            print(f"Shadow model {shadow_idx} already exists, skipping...")
            continue

        # Create config for this shadow model
        shadow_cfg = deepcopy(cfg)
        shadow_cfg.task.output_dir = str(model_output_dir)
        # shadow_cfg.runtime.seed=shadow_idx

        # Create subset dataset
        # Get the membership mask for this shadow model
        in_mask = shadow_membership_mask[:, shadow_idx].tolist()

        # For canaries, flip their labels
        shadow_canary_mask = (
            canary_mask & shadow_membership_mask[:, shadow_idx]
        ).tolist()

        shadow_dataset_iter = deepcopy(shadow_dataset)

        # Subset the dataset
        shadow_dataset_iter.subset_dataset(in_mask, shadow_canary_mask)

        # Train model (you'll need to modify classifier.py to accept a dataset directly)
        # For now, this assumes you can call train_model with the config
        print(f"Training shadow model {shadow_idx}...")
        classifier(shadow_cfg, train_dataset=shadow_dataset_iter)

    prop_scores = None
    if cfg.lira.propensity is not None:
        # load a propensity score weights
        with open(cfg.lira.propensity, "r") as f:
            prop_scores = json.load(f)

    # Collect predictions from all shadow models
    print("\n[4/5] Collecting predictions from shadow models...")
    all_shadow_logits = []
    all_shadow_propensity = []
    # print( full_dataset.patient_ids)
    # input()
    for shadow_idx in tqdm(
        range(cfg.lira.num_shadow_models), desc="Collecting predictions"
    ):
        model_path = shadow_models_dir / f"shadow_{shadow_idx}" / "best_model.pt"

        # Predict on full dataset
        # logits = predict_logits(str(model_path), full_dataset, device, cfg)
        shadow_cfg = deepcopy(cfg)
        # shadow_cfg.task.output_dir = str(model_output_dir)
        shadow_cfg.task.output_dir = str(os.path.dirname(model_path))
        shadow_cfg.training.test = True
        logits = (
            classifier(shadow_cfg, test_dataset=full_dataset)
            .select(pl.col("logits"))
            .to_series()
            .to_list()
        )
        logits = torch.tensor(logits)
        if logits.dim() == 1:
            logits = logits.unsqueeze(-1)
        if logits.size(-1) == 1:
            logits = torch.cat([-logits, logits], dim=1)
        all_shadow_logits.append(logits.unsqueeze(1))  # Add shadow dimension
        if prop_scores is not None:
            propensity = torch.tensor(
                [prop_scores[item] for item in full_dataset.patient_ids],
                dtype=logits.dtype,
            )  # num_samples
            all_shadow_propensity.append(
                propensity.unsqueeze(1)
            )  # shadow propensity scores if passed

    # Stack: (num_samples, num_shadow, num_classes)
    shadow_logits = torch.cat(all_shadow_logits, dim=1)
    if prop_scores is not None:
        propensity = torch.cat(
            all_shadow_propensity, dim=1
        )  # (num_samples, num_shadow)

    # Add augmentation dimension (we don't use augmentation, so size=1)
    shadow_logits = shadow_logits.unsqueeze(
        2
    )  # (num_samples, num_shadow, 1, num_classes)
    if prop_scores is not None:
        propensity = propensity.unsqueeze(2)  # (num_samples, num_shadow, 1)

    # Save shadow logits
    torch.save(shadow_logits, attack_results_dir / "shadow_logits.pt")
    if prop_scores is not None:
        torch.save(propensity, attack_results_dir / "propensity.pt")

    # Run LiRA attack
    print("\n[5/5] Running LiRA attack...")
    labels = torch.tensor(full_dataset.labels).squeeze().long()

    print(shadow_logits.shape, labels.shape)

    # Compute scores
    shadow_scores = {
        "hinge": hinge_score(shadow_logits, labels),
        "logit": logit_score(shadow_logits, labels),
    }

    # Focus on canaries only
    canary_scores = {
        name: scores[canary_indices] for name, scores in shadow_scores.items()
    }
    canary_membership = shadow_membership_mask[canary_indices]
    if prop_scores is not None:
        propensity = propensity[canary_indices]

    all_metrics = {}

    # Global threshold attack
    print("\n--- Global Threshold Attack ---")
    for score_name, scores in canary_scores.items():
        print(f"\n{score_name.upper()} scores:")
        print("scores", scores.shape)
        print("canary_membership", canary_membership.shape)
        metrics = evaluate_attack(
            attack_scores=scores[:, :, 0].reshape(-1),  # Flatten
            attack_membership=canary_membership.reshape(-1),
            output_dir=attack_results_dir,
            suffix=f"global_{score_name}",
            propensity_vector=propensity.reshape(-1)
            if prop_scores is not None
            else None,  # Flatten
        )
        all_metrics[
            f"global_{score_name}"
            if prop_scores is None
            else f"global_{score_name}_propensity"
        ] = metrics

    # LiRA attack (leave-one-out)
    print("\n--- LiRA Attack ---")
    for score_name, scores in canary_scores.items():
        print(f"\n{score_name.upper()} scores:")
        attack_scores, attack_membership = lira_attack_loo(
            shadow_scores=scores,
            shadow_membership_mask=canary_membership,
        )
        # TODO: incorporate mask
        metrics = evaluate_attack(
            attack_scores=attack_scores,
            attack_membership=attack_membership,
            output_dir=attack_results_dir,
            suffix=f"lira_{score_name}",
            propensity_vector=propensity.reshape(-1)
            if prop_scores is not None
            else None,  # Flatten
        )
        all_metrics[
            f"lira_{score_name}"
            if prop_scores is None
            else f"lira_{score_name}_propensity"
        ] = metrics

    # Save all metrics

    with open(attack_results_dir / "all_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n" + "=" * 80)
    print("LiRA Attack Experiment Complete!")
    print(f"Results saved to: {attack_results_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()