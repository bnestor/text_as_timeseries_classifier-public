"""
hyperparameter_tune.py

Hyperparameter tuning for the classifier using Optuna and Hydra.
"""

import torch
import torch.nn as nn
import optuna
from opacus import PrivacyEngine
from opacus.data_loader import DPDataLoader
import hydra
from omegaconf import OmegaConf, DictConfig
import os
import copy
from typing import Any
import logging

from classifier import MEDSClassifcationDataset, load_data
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class ObjectiveFunction:
    """Optuna objective function for hyperparameter optimization."""

    def __init__(self, cfg: DictConfig):
        """
        Initialize the objective function with base configuration.

        Args:
            cfg: Base Hydra configuration
        """
        self.base_cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Pre-load and cache datasets to avoid reloading in each trial
        self.train_data = load_data(cfg.data.train_data_path)
        self.val_data = load_data(cfg.data.validation_data_path)

    def __call__(self, trial: optuna.Trial) -> float:
        """
        Objective function called for each trial.

        Args:
            trial: Optuna trial object

        Returns:
            Validation metric (lower is better)
        """
        # Create a copy of the base config for this trial
        cfg = copy.deepcopy(self.base_cfg)

        # Suggest hyperparameters
        cfg = self._suggest_hyperparameters(trial, cfg)

        # Update output directory to include trial number
        cfg.task.output_dir = os.path.join(cfg.task.output_dir, f"trial_{trial.number}")
        os.makedirs(cfg.task.output_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(cfg.task.output_dir, "config.yaml"))

        try:
            # Load embedding model for this trial
            logger.info(
                f"Trial {trial.number}: Loading embedding model {cfg.model.embedding_model_name}"
            )
            embedding_model = SentenceTransformer(
                cfg.model.embedding_model_name, model_kwargs={"torch_dtype": "float16"}
            )
            embedding_model.to(self.device)

            tokenizer = None
            if cfg.model.name is not None:
                tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

            # Create datasets
            train_dataset = MEDSClassifcationDataset(
                sequences=self.train_data["sequence"].to_list(),
                embedding_model=embedding_model,
                setting=cfg.task.setting,
                padding=cfg.model.padding,
                tokenizer=tokenizer,
                max_sequence_length=cfg.model.max_sequence_length,
            )
            train_dataset.extract_labels(
                cfg.task,
                truncate_ragged_lines=True,
                strategy="tokenize" if tokenizer is not None else "embed_events",
            )

            val_dataset = MEDSClassifcationDataset(
                sequences=self.val_data["sequence"].to_list(),
                embedding_model=embedding_model,
                setting=cfg.task.setting,
                padding=cfg.model.padding,
                tokenizer=tokenizer,
                max_sequence_length=cfg.model.max_sequence_length,
            )
            val_dataset.extract_labels(
                cfg.task,
                truncate_ragged_lines=True,
                strategy="tokenize" if tokenizer is not None else "embed_events",
            )

            # Train model and get validation metric
            val_metric = self._train_and_evaluate(
                cfg, train_dataset, val_dataset, trial, embedding_model
            )

            # Clean up to save memory
            del embedding_model
            del train_dataset
            del val_dataset
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            print(cfg)
            return val_metric

        except Exception as e:
            logger.error(f"Trial {trial.number} failed with error: {str(e)}")
            raise optuna.TrialPruned()

    def _suggest_hyperparameters(
        self, trial: optuna.Trial, cfg: DictConfig
    ) -> DictConfig:
        """
        Suggest hyperparameters for the trial based on config search space.

        Args:
            trial: Optuna trial object
            cfg: Configuration to update

        Returns:
            Updated configuration
        """

        search_space = cfg.get("optuna", {}).get("search_space", {})

        assert len(search_space) > 0
        print("Search Space:", search_space)

        for param_name, param_config in search_space.items():
            param_type = param_config.get("type")

            if param_type == "categorical":
                value = trial.suggest_categorical(param_name, param_config["choices"])
            elif param_type == "float":
                value = trial.suggest_float(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                    log=param_config.get("log", False),
                )
            elif param_type == "int":
                value = trial.suggest_int(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                    step=param_config.get("step", 1),
                )
            else:
                logger.warning(f"Unknown parameter type: {param_type} for {param_name}")
                continue

            print(param_name, value)
            # Map parameter to config location
            cfg = self._set_config_value(cfg, param_name, value)

        return cfg

    def _set_config_value(self, cfg: DictConfig, param_name: str, value: Any):
        """
        Set a configuration value based on parameter name.
        Maps flat parameter names to nested config structure.
        """
        # Define mapping from parameter names to config paths
        param_mapping = {
            "embedding_model": ("model", "embedding_model_name"),
            "learning_rate": ("training", "learning_rate"),
            "batch_size": ("training", "batch_size"),
            "max_epochs": ("training", "max_epochs"),
            "hidden_dim": ("model", "hidden_dim"),
            "pooling": ("model", "pooling"),
            "loss_function": ("training", "loss_function"),
            "early_stopping_patience": ("training", "early_stopping_patience"),
            "dropout": ("model", "dropout"),
            "max_sequence_length": ("model", "max_sequence_length"),
        }

        if param_name in param_mapping:
            path = param_mapping[param_name]
            if len(path) == 2:
                cfg[path[0]][path[1]] = value
            elif len(path) == 3:
                cfg[path[0]][path[1]][path[2]] = value
        else:
            logger.warning(f"No mapping defined for parameter: {param_name}")

        return cfg

    def _train_and_evaluate(
        self,
        cfg: DictConfig,
        train_dataset,
        val_dataset,
        trial: optuna.Trial,
        embedding_model,
    ) -> float:
        """
        Train the model and return validation metric.

        Args:
            cfg: Configuration
            train_dataset: Training dataset
            val_dataset: Validation dataset
            trial: Optuna trial for pruning
            embedding_model: The embedding model

        Returns:
            Validation loss
        """
        from torch.utils.data import DataLoader
        import numpy as np

        device = self.device

        # Get embedding dimension
        # embedding_dim = embedding_model.get_sentence_embedding_dimension()
        embedding_dim = embedding_model.get_embedding_dimension()

        # Create model with dropout support
        from classifier import SimpleClassifier

        # We'll need to modify SimpleClassifier to accept dropout_rate
        # For now, use the existing one
        if cfg.model.name is None:
            model = SimpleClassifier(
                embedding_dim=embedding_dim,
                hidden_dim=cfg.model.hidden_dim,
                num_classes=train_dataset.num_classes,
                pooling=cfg.model.pooling,
                dropout=cfg.model.dropout,
            )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg.model.name,
                num_labels=1,
                # num_labels=2,
                # id2label={0:"absent",1:"present"},
                # label2id={"absent":0,"present":1},
                classifier_dropout=cfg.model.dropout,
            )
        model.to(device)

        # Select loss function
        if cfg.training.loss_function == "BCEWithLogits":
            criterion = nn.BCEWithLogitsLoss()
        elif cfg.training.loss_function == "MSE":
            criterion = nn.MSELoss()
        elif cfg.training.loss_function == "L1":
            criterion = nn.L1Loss()
        elif cfg.training.loss_function == "Huber":
            criterion = nn.HuberLoss()
        else:
            criterion = nn.BCEWithLogitsLoss()

        # Create optimizer
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.training.learning_rate)

        # Create dataloaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=min(
                cfg.training.num_workers, 4
            ),  # Limit workers for parallel trials
        )
        train_dataloader = DPDataLoader.from_data_loader(
            train_dataloader, distributed=False
        )

        val_dataloader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )

        if cfg.training.epsilon is not None:
            # set up the privacy engine for DP-SGD
            delta = 1 / len(train_dataset)
            MAX_GRAD_NORM = 0.1

            privacy_engine = PrivacyEngine()

            model_gc, optimizer_gc, criterion_gc, train_dataloader = (
                privacy_engine.make_private_with_epsilon(
                    module=model,
                    optimizer=optimizer,
                    data_loader=train_dataloader,
                    target_delta=delta,
                    target_epsilon=cfg.training.epsilon,
                    epochs=cfg.training.max_epochs,
                    max_grad_norm=MAX_GRAD_NORM,
                    criterion=criterion,
                    grad_sample_mode="ghost",
                )
            )
        else:
            model_gc = model
            optimizer_gc = optimizer
            criterion_gc = criterion

        scaler = torch.amp.GradScaler("cuda", enabled=cfg.training.epsilon is None)

        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(cfg.training.max_epochs):
            # Training
            model_gc.train()
            train_losses = []

            for batch in train_dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer_gc.zero_grad()

                # input_embeddings = batch["input_embeddings"]
                # attention_mask = batch.get("attention_mask", None)
                labels = batch.pop("labels")

                # logits = model_gc(input_embeddings, attention_mask)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=cfg.training.epsilon is None,
                ):
                    logits = model_gc(**batch)

                if not (isinstance(logits, torch.Tensor)):
                    # print(logits)
                    logits = logits.logits

                loss = criterion_gc(logits.squeeze(), labels.squeeze())

                # loss.backward()
                # optimizer_gc.step()

                scaler.scale(loss).backward()
                scaler.step(optimizer_gc)
                scaler.update()

                train_losses.append(loss.item())

            # Validation
            model.eval()
            val_losses = []

            with torch.no_grad():
                for batch in val_dataloader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    # input_embeddings = batch["input_embeddings"]
                    # attention_mask = batch.get("attention_mask", None)
                    labels = batch.pop("labels")

                    # logits = model_gc(input_embeddings, attention_mask)
                    logits = model_gc(**batch)
                    if not (isinstance(logits, torch.Tensor)):
                        # print(logits)
                        logits = logits.logits
                    val_loss = criterion_gc(logits.squeeze(), labels.squeeze())
                    val_losses.append(val_loss.item())

            epoch_val_loss = np.mean(val_losses)

            # Report to Optuna for pruning
            trial.report(epoch_val_loss, epoch)

            # Check if trial should be pruned
            if trial.should_prune():
                raise optuna.TrialPruned()

            if cfg.training.epsilon is None:
                # Early stopping
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    patience_counter = 0
                    # Save best model
                    torch.save(
                        model.state_dict(),
                        os.path.join(cfg.task.output_dir, "best_model.pt"),
                    )
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.training.early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
            else:
                # Save best model every epoch for DP (no early stopping)
                torch.save(
                    model.state_dict(),
                    os.path.join(cfg.task.output_dir, "best_model.pt"),
                )
                best_val_loss = epoch_val_loss

        return best_val_loss


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="hyperparameter_config"
)
def main(cfg: DictConfig):
    """
    Main function for hyperparameter tuning.

    Args:
        cfg: Hydra configuration
    """
    logger.info("Starting hyperparameter tuning with Optuna")
    logger.info(f"Base configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Create study
    study_name = cfg.get("optuna", {}).get("study_name", "classifier_hpo")
    storage = cfg.get("optuna", {}).get("storage", None)
    n_trials = cfg.get("optuna", {}).get("n_trials", 50)

    # Create or load study
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5, n_warmup_steps=10, interval_steps=1
    )

    sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        pruner=pruner,
        sampler=sampler,
    )

    # Create objective function
    objective = ObjectiveFunction(cfg)

    # Run optimization
    logger.info(f"Running {n_trials} trials")
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=True,
        n_jobs=cfg.get("optuna", {}).get("n_jobs", 1),  # Parallel trials
    )

    # Print results
    logger.info("Optimization completed!")
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value: {study.best_value}")
    logger.info("Best parameters:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")

    # Save best parameters to a config file
    best_cfg = copy.deepcopy(cfg)
    for key, value in study.best_params.items():
        # Map parameters back to config
        if key == "embedding_model":
            best_cfg.model.embedding_model_name = value
        elif key == "learning_rate":
            best_cfg.training.learning_rate = value
        elif key == "batch_size":
            best_cfg.training.batch_size = value
        elif key == "max_epochs":
            best_cfg.training.max_epochs = value
        elif key == "hidden_dim":
            best_cfg.model.hidden_dim = value
        elif key == "pooling":
            best_cfg.model.pooling = value
        elif key == "loss_function":
            best_cfg.training.loss_function = value
        elif key == "early_stopping_patience":
            best_cfg.training.early_stopping_patience = value
        elif key == "dropout":
            best_cfg.model.dropout = value
        # elif key == "max_sequence_length":
        #     best_cfg.model.max_sequence_length = value

    # Save best config
    best_config_path = os.path.join(cfg.task.output_dir, "best_config.yaml")
    with open(best_config_path, "w") as f:
        OmegaConf.save(best_cfg, f)
    logger.info(f"Best configuration saved to {best_config_path}")

    # Create optuna visualization (if plotly is available)
    try:
        # import plotly
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
            plot_slice,
        )

        # Save plots
        plot_dir = os.path.join(cfg.task.output_dir, "optuna_plots")
        os.makedirs(plot_dir, exist_ok=True)

        fig1 = plot_optimization_history(study)
        fig1.write_html(os.path.join(plot_dir, "optimization_history.html"))

        fig2 = plot_param_importances(study)
        fig2.write_html(os.path.join(plot_dir, "param_importances.html"))

        fig3 = plot_slice(study)
        fig3.write_html(os.path.join(plot_dir, "slice_plot.html"))

        logger.info(f"Optuna visualizations saved to {plot_dir}")
    except ImportError:
        logger.warning("plotly not available. Skipping visualizations.")

    return study


if __name__ == "__main__":
    main()
