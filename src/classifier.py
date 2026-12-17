"""
downstream_task.py

train a model to classify a downstream task.

We Use 3 tasks: 1) Cox proportional Hazard deep learning model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import lightning as ptl
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint


from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import polars as pl
from opacus import PrivacyEngine
from opacus.data_loader import DPDataLoader

import numpy as np
from codecarbon import track_emissions

# tasks
from survival import one_year_survival
from first_recist import extract_first_recist
from los_icu import extract_los_icu
from readmission_icu import extract_readmission_icu
from mortality_icu import extract_mortality_icu

from src.models import (
    SimpleClassifier,
)  # same as huggingface classification head, but with different pooling options

from typing import List, Any, Optional
import os
import glob
from io import StringIO
from tqdm import tqdm, trange
from tqdm.contrib.concurrent import process_map  # or thread_map
import re
from datetime import datetime, timedelta
from line_profiler import profile
import itertools
# from multiprocessing import Pool

import sklearn.metrics


import hydra
from omegaconf import OmegaConf, DictConfig

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class MEDSClassifcationDataset(Dataset):
    def __init__(
        self,
        sequences: List[str],
        embedding_model: Any,
        setting="static",
        padding: Optional[str] = None,
        max_sequence_length: int = 128,
        tokenizer: Optional[str] = None,
        sample_weights: Optional[dict] = None,
    ):
        """
         sequences: list of text sequences in the format described
        labels: list of classification labels
        """
        self.sequences = sequences
        self.embedding_model = embedding_model
        # put embedding model on cpu
        self.padding = padding
        if self.padding is not None:
            assert self.padding in ["max_length"]
        self.max_sequence_length = max_sequence_length
        self.tokenizer = tokenizer
        self.sample_weights = sample_weights
        # TODO: assert every item in sequences is in sample_weights

    def __len__(self):
        return len(self.sequences)

    def subset_dataset(
        self, subset_mask: list, canary_mask: Optional[list] = None
    ) -> None:
        """
        Optional function to enable LiRA attacks.
        """
        assert len(self.sequences) == len(subset_mask)

        if canary_mask is None:
            # no canaries, just create a canary_mask of all zeros
            canary_mask = [False] * len(subset_mask)
        assert len(canary_mask) == len(subset_mask)

        new_sequences = []
        new_labels = []
        for sequence, label, subset_mask, canary_mask in zip(
            self.sequences, self.labels, subset_mask, canary_mask
        ):
            if subset_mask:
                new_sequences.append(sequence)
                if canary_mask:
                    new_labels.append(1 - label)  # flip the label
                else:
                    new_labels.append(label)

        self.sequences = new_sequences
        self.labels = new_labels

    @profile
    def extract_labels(
        self,
        task_config: DictConfig,
        strategy: str = "embed_events",
        truncate_ragged_lines: bool = False,
        ignore_errors: bool = True,
    ):
        """
        extract labels from the sequences based on the task configuration

        We must handle several cases here.
        first, we must match the inclusion criteria.
        first we must modify the data to suit input_data. The input_data.cutoff can either be "static", None, an integer, or "at_first_event".
        """

        CLEAN_RE = re.compile(r"[^A-Za-z0-9,. :\-_#%()!\\/\n]")

        # filter covariates to match the inclusion criteria
        cached_df = {}
        filtered_sequences = []
        self.labels = []
        for sample in tqdm(
            self.sequences, desc="[1/3] Inclusion filtering"
        ):  # 26ms per hit
            patient_id = None
            if isinstance(sample, tuple):
                patient_id, sample = sample
            if task_config.inclusion_criteria.has_event is not None:  # 125 ms per hit
                if isinstance(
                    task_config.inclusion_criteria.has_event, str
                ):  # 100 ms per hit
                    if task_config.inclusion_criteria.has_event not in sample:
                        # print(sample, type(sample), task_config.inclusion_criteria.has_event)
                        continue
                else:
                    # assert it is in list, tuple, ListConfig
                    if all(
                        [
                            item in sample  # 179 ms per hit
                            for item in task_config.inclusion_criteria.has_event
                        ]
                    ):
                        # ok to procede
                        pass
                    else:
                        # This individual is missing data
                        continue

            if task_config.inclusion_criteria.min_num_events is not None:
                before_event, _, after_event = sample.partition("<event>")
                # static_data = before_event.strip()
                dynamic_data, _, _ = after_event.partition("</event>")
                dynamic_data = dynamic_data.strip()
                # dynamic_data = sample.split("<event>")[1].split("</event>")[0].strip() # 628 ms per hit
                newlines_count = (
                    dynamic_data.replace("\n\n", "\n")  # 136  ms per hit
                    .replace("\n</event>", "</event>")  # 185 ms per hit
                    .count("\n")  # 199 ms per hit
                )
                if (
                    newlines_count < task_config.inclusion_criteria.min_num_events
                ):  # 100 ms per hit
                    continue

                # read the csv and make sure that include criteria are in the code column
                if task_config.inclusion_criteria.has_event is not None:
                    # load_dynamic data into a polars dataframe
                    with StringIO() as csv_buffer:
                        dynamic_data = re.sub(  # 877 ms per hit
                            r"[^A-Za-z0-9,. :\-_#%()!\\/\n]", "", dynamic_data
                        )
                        # dynamic_data = CLEAN_RE.sub("", dynamic_data)
                        csv_buffer.write(dynamic_data)
                        csv_buffer.seek(0)
                        df = pl.read_csv(  # 1212 ms per hit
                            csv_buffer,
                            truncate_ragged_lines=truncate_ragged_lines,
                            infer_schema_length=10000,
                            ignore_errors=ignore_errors,
                        )
                    df = df.filter(pl.col("code").is_not_null())  # 568 ms per hit

                    if isinstance(
                        task_config.inclusion_criteria.has_event, str
                    ):  # 129 ms per hit
                        if (
                            len(
                                df.filter(
                                    pl.col("code").str.contains(
                                        task_config.inclusion_criteria.has_event
                                    )
                                )
                            )
                            == 0
                        ):
                            # print(sample, type(sample), task_config.inclusion_criteria.has_event)
                            continue
                    else:
                        # assert it is in list, tuple, ListConfig
                        if all(
                            [
                                len(
                                    df.filter(pl.col("code").str.contains(has_event))
                                )  # 335 ms per hit
                                > 0
                                for has_event in task_config.inclusion_criteria.has_event
                            ]
                        ):
                            # ok to procede
                            pass
                        else:
                            # This individual is missing data
                            continue

                    # append df to cache to avoid future read times?
                    # convert timestamp to datetime
                    # df = df.with_columns(pl.col("timestamp").str.to_datetime())
                    try:
                        df = df.with_columns(
                            pl.col("time").str.to_datetime(
                                format="%Y-%m-%dT%H:%M:%S%.f", strict=False
                            )
                        )  # 3144 ms per hit before explicit format, after explicit format: 882 ms / hit
                    except Exception as e:
                        print(e)
                        print("TIME CONVERSION FAILED")
                        # self.labels.append(
                        #     np.asarray([np.nan]).squeeze().reshape(1, -1)
                        # )
                        continue

                    df = df.with_columns(pl.col("time").fill_null(strategy="forward"))

                    # print()
                    # print(df.filter(pl.col("code").eq("MEDS_DEATH")).select("time") , df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min())
                    # print((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min()))
                    # print(type((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min())))
                    # print((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min()).to_series().dt.total_days())

                    # execute the polars operation in task_config.task_config.operation to extract the label
                    # df = df.select(eval(task_config.task.operation))
                    safe_namespace = {"df": df, "pl": pl}
                    if task_config.name == "recist_class":
                        result = extract_first_recist(df)
                        if result is None:
                            result = np.asarray([np.nan])
                    elif task_config.name == "survival":
                        try:
                            result = one_year_survival(df)
                        except Exception as e:
                            print(e)
                            print("SURVIVAL EXTRACTION FAILED")
                            result = np.asarray(
                                [np.nan]
                            )  # some synthetic data generate invalid dates that do not get caught until here.
                    elif task_config.name == "readmission":
                        result = extract_readmission_icu(df)  # 2699 ms per hit
                    elif task_config.name == "los":
                        result = extract_los_icu(df)
                    elif task_config.name == "mortality":
                        result = extract_mortality_icu(df)
                    else:
                        result = eval(
                            task_config.task_config.operation,
                            {"__builtins__": {}},
                            safe_namespace,
                        ).to_numpy()[0]
                        if result is None:
                            result = np.bool_(False)
                    self.labels.append(
                        result.squeeze().reshape(1, -1)
                    )  # make sure it is a 2d array for concatenation later
                    # print(df, result)

            if patient_id is not None:
                filtered_sequences.append((patient_id, sample))
            else:
                filtered_sequences.append(sample)

            if patient_id:
                cached_df[patient_id] = df

        print(
            f"Before filtering there were {len(self.sequences)} sequences. After inclusion/exclusion criteria there are {len(filtered_sequences)} sequences"
        )
        self.sequences = filtered_sequences

        assert len(self.sequences) > 0

        # now extract the task labels
        if len(self.labels) == len(self.sequences):
            pass
        else:
            # create the labels
            self.labels = []
            for sample in tqdm(self.sequences, desc="[2/3] Label extraction"):
                if isinstance(sample, tuple):
                    patient_id, sample = sample
                # static_data = sample.split("<event>")[0].strip() # 371 ms per hit
                # dynamic_data = sample.split("<event>")[1].split("</event>")[0].strip() # 546 ms per hit

                before_event, _, after_event = sample.partition("<event>")
                static_data = before_event.strip()
                df = cached_df.get(patient_id, None)
                if df is None:
                    dynamic_data, _, _ = after_event.partition("</event>")
                    dynamic_data = dynamic_data.strip()

                    # load_dynamic data into a polars dataframe
                    with StringIO() as csv_buffer:
                        # dynamic_data = re.sub(
                        #     r"[^A-Za-z0-9,. :\-_#%()!\\/\n]", "", dynamic_data # 882 ms per hit
                        # )
                        dynamic_data = CLEAN_RE.sub("", dynamic_data)
                        csv_buffer.write(dynamic_data)
                        csv_buffer.seek(0)
                        try:
                            df = pl.read_csv(  # 1154 ms per hit
                                csv_buffer,
                                truncate_ragged_lines=truncate_ragged_lines,
                                infer_schema_length=10000,
                                ignore_errors=ignore_errors,
                            )
                        except Exception:
                            self.labels.append(
                                np.asarray([np.nan]).squeeze().reshape(1, -1)
                            )
                            continue

                    # drop codes with None
                    df = df.filter(pl.col("code").is_not_null())  # 568 ms per hit

                    # convert timestamp to datetime
                    # df = df.with_columns(pl.col("timestamp").str.to_datetime())
                    try:
                        df = df.with_columns(
                            pl.col("time").str.to_datetime(strict=False)
                        )  # 3144 ms per hit
                    except Exception as e:
                        print(e)
                        print("TIME CONVERSION FAILED")
                        self.labels.append(
                            np.asarray([np.nan]).squeeze().reshape(1, -1)
                        )
                        continue

                    df = df.with_columns(pl.col("time").fill_null(strategy="forward"))

                # print()
                # print(df.filter(pl.col("code").eq("MEDS_DEATH")).select("time") , df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min())
                # print((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min()))
                # print(type((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min())))
                # print((df.filter(pl.col("code").eq("MEDS_DEATH")).select("time")-df.filter(pl.col("code").str.starts_with("PROCEDURE//START//Biopsy")).select("time").min()).to_series().dt.total_days())

                # execute the polars operation in task_config.task_config.operation to extract the label
                # df = df.select(eval(task_config.task.operation))
                safe_namespace = {"df": df, "pl": pl}
                if task_config.name == "recist_class":
                    result = extract_first_recist(df)
                    if result is None:
                        result = np.asarray([np.nan])
                elif task_config.name == "survival":
                    try:
                        result = one_year_survival(df)
                    except Exception as e:
                        print(e)
                        print("SURVIVAL EXTRACTION FAILED")
                        result = np.asarray(
                            [np.nan]
                        )  # some synthetic data generate invalid dates that do not get caught until here.
                elif task_config.name == "readmission":
                    result = extract_readmission_icu(df)  # 2699 ms per hit
                elif task_config.name == "los":
                    result = extract_los_icu(df)
                elif task_config.name == "mortality":
                    result = extract_mortality_icu(df)
                else:
                    result = eval(
                        task_config.task_config.operation,
                        {"__builtins__": {}},
                        safe_namespace,
                    ).to_numpy()[0]
                    if result is None:
                        result = np.bool_(False)
                self.labels.append(
                    result.squeeze().reshape(1, -1)
                )  # make sure it is a 2d array for concatenation later
                # print(df, result)

        self.labels = np.concatenate(self.labels, axis=0).astype(
            np.float32
        )  # i.e. if it is multiclass, we want to have a 2 d array of labels

        # assert that not all labels are nan
        assert not (all(np.isnan(self.labels)))

        # assert that self.sequencesa nd se;f.labels are the same length
        assert len(self.sequences) == len(self.labels), (
            f"There are {len(self.sequences)} sequences, but {len(self.labels)} labels"
        )

        # drop labels and samples where labels are nan
        if any(np.isnan(self.labels)):
            filtered_sequences = []
            new_labels = []
            for seq, label in zip(self.sequences, self.labels):
                if np.any(np.isnan(label)):
                    continue
                else:
                    filtered_sequences.append(seq)
                    new_labels.append(label.squeeze().reshape(1, -1))
            self.sequences = filtered_sequences
            self.labels = np.concatenate(new_labels, axis=0).astype(np.float32)

        assert np.mean(self.labels) < 1, "All labels are 1"
        assert np.mean(self.labels) > 0, "All labels are 0"

        self.num_classes = self.labels.shape[1]

        assert len(self.sequences) == len(self.labels), (
            f"There are {len(self.sequences)} sequences, but {len(self.labels)} labels"
        )

        # now remove the task_config.exlude_columns from the dynamic data and adjust the input data using cutoff and cutoff_arg
        exclude_columns = None
        if task_config.task_config.exclude_columns is not None:
            exclude_columns = task_config.task_config.exclude_columns
            if isinstance(exclude_columns, str):
                exclude_columns = [exclude_columns]
        offset_hours = getattr(task_config.input_data, "cutoff_arg_offset_hours", 0)
        sexes = []
        ages = []
        new_sequences = []
        patient_ids = []
        for sample in tqdm(self.sequences, desc="[3/3] Covariate extraction"):
            patient_id = None
            if isinstance(sample, tuple):
                patient_id, sample = sample

            before_event, _, after_event = sample.partition("<event>")  # 221
            static_data = before_event.strip()  # 6.9
            df = cached_df.get(patient_id, None)
            if df is None:
                dynamic_data, _, _ = after_event.partition("</event>")  # 286.9
                dynamic_data = dynamic_data.strip()  # 82

                # static_data = sample.split("<event>")[0].strip() # 282 ms per hit
                # dynamic_data = sample.split("<event>")[1].split("</event>")[0].strip() # 547 ms per hit

                with StringIO() as csv_buffer:
                    # dynamic_data = re.sub(
                    #     r"[^A-Za-z0-9,. :\-_#%()!\\/\n]", "", dynamic_data # 859 ms per hit
                    # )
                    dynamic_data = CLEAN_RE.sub("", dynamic_data)  # 1745 ms per hit
                    csv_buffer.write(dynamic_data)
                    csv_buffer.seek(0)
                    try:
                        df = pl.read_csv(  # 1225 ms per hit
                            csv_buffer,
                            truncate_ragged_lines=truncate_ragged_lines,
                            infer_schema_length=10000,
                            ignore_errors=ignore_errors,
                            schema_overrides={"time": pl.String},
                        )
                    except Exception as e:
                        print(e)
                        raise

                # drop codes with None
                df = df.filter(pl.col("code").is_not_null())

            # if time is a datetime, convert it to string for compatability with generation
            if not (isinstance(df.schema["time"], pl.String)):
                # convert to string with sprintf
                df = df.with_columns(
                    pl.col("time").dt.strftime("%Y-%m-%dT%H:%M:%S.000000").alias("time")
                )

            if exclude_columns is not None:
                for exclude_column in exclude_columns:
                    if exclude_column not in df.columns:
                        continue
                    df = df.filter(
                        ~pl.col("code").is_in(exclude_columns)
                    )  # 595 ms per hit

            if task_config.input_data.cutoff == "static":
                # remove all data from df
                df = pl.DataFrame(columns=df.columns)
            elif task_config.input_data.cutoff == "at_first_event":
                cutoff_arg = task_config.input_data.cutoff_arg
                if not df.select(pl.col("code").str.contains(cutoff_arg).any()).item():
                    raise ValueError(
                        f"Cutoff argument {cutoff_arg} not found in dataframe columns."
                    )

                if True:
                    # fallback to string implementation
                    first_event_time = (
                        df.filter(
                            pl.col("code").str.contains(cutoff_arg)
                        )  # 227 ms per hit
                        # .select(pl.col("timestamp"))
                        .select(pl.col("time"))
                        .to_numpy()[0][0]
                    )
                    # offset
                    if offset_hours > 0:
                        # add this offset to the time
                        # print(f"adding {task_config.input_data.cutoff_arg_offset_hours} to offset")
                        # print("first_event_time", first_event_time, type(first_event_time))
                        
                        date_obj = datetime.strptime(
                            first_event_time, "%Y-%m-%dT%H:%M:%S.%f"
                        )
                        date_obj += timedelta(
                            hours=task_config.input_data.cutoff_arg_offset_hours
                        )
                        first_event_time = date_obj.strftime("%Y-%m-%dT%H:%M:%S.%f")

                    # print()
                    # print(first_event_time, type(first_event_time))
                    # print(df.schema)

                    df = df.filter(pl.col("time") <= first_event_time)  # 695 ms per hit

            elif isinstance(task_config.input_data.cutoff, int):
                # like pandas iloc[:cutoff_arg]
                df = df.slice(0, task_config.input_data.cutoff_arg)
            elif task_config.input_data.cutoff is None:
                # keep all the data (i,e, readmission prediction
                pass
            else:
                raise ValueError(
                    f"Invalid cutoff type: {task_config.input_data.cutoff}"
                )

            with StringIO() as csv_buffer:
                df.write_csv(csv_buffer)  # 790 ms per hit
                csv_string = csv_buffer.getvalue()

            # option 1: embed each individual sequence string

            csv_string = csv_string.split(
                "\n"
            )  # make sure there are no extra newlines # 193 ms per hit
            embedding_strings = [static_data] + csv_string

            # option 2: make one large string and embedd it.
            # embedding_strings = f"{static_data}\n<csv>\n{csv_string}</csv>"

            # embedding_strings = [ # 4.9s
            #     s for s in embedding_strings if s.strip() != "" # 5.6s
            # ]  # remove empty strings

            # use itertools ifilter for speed
            embedding_strings = list(
                itertools.filterfalse(lambda x: x.strip() == "", embedding_strings)
            )  # 10.2s

            assert len(embedding_strings) > 0, (
                "No data left after filtering. Please check your inclusion criteria and cutoff settings."
            )

            # print(embedding_strings)

            if strategy == "embed_events":
                if len(embedding_strings) > self.max_sequence_length:
                    # print("There are more sequences than permitted in embedding")
                    embedding_strings = embedding_strings[: self.max_sequence_length]
                # each event gets its own embedding
                vectors = self.embedding_model.encode(
                    embedding_strings, show_progress_bar=False
                )  # this is just to warm up the model and move it to the correct device
            elif strategy == "embed_all":
                vectors = self.embedding_model.encode(
                    "\n".join(embedding_strings), show_progress_bar=False
                )
            elif strategy == "tokenize":
                assert self.tokenizer is not None
                # vectors = self.tokenizer(
                #     "\n".join(embedding_strings),
                #     truncation=True,
                #     padding=self.padding,
                #     max_length=self.max_sequence_length,
                #     return_tensors="pt",
                # )
                vectors = "\n".join(embedding_strings)
            else:
                raise NotImplementedError

            # print("vectors", type(vectors))

            new_sequences.append(vectors)
            if patient_id is not None:
                patient_ids.append(patient_id)

            if "DEMOGRAPHIC//F" in static_data:
                sexes.append(1)
            elif "DEMOGRAPHIC//M" in static_data:
                sexes.append(0)
            else:
                sexes.append(np.nan)

            age = (
                df.filter(
                    pl.col("code").str.contains("age_at_diagnosis")
                )  # 499 ms per hit
                .select("numeric_value")
                .to_series()
                .to_list()
            )
            try:
                age = np.asarray(age).squeeze().astype(float)
            except ValueError:
                age = np.asarray(np.nan)
            if age.size == 0:
                age = np.asarray(np.nan)
            age = np.min(age)
            ages.append(age)

            # self.sequences[self.sequences.index(sample)] = new_sample

            # preprocess the vector embeddings

        self.sequences = new_sequences
        self.patient_ids = patient_ids
        self.sex = np.asarray(sexes)
        self.age = np.asarray(ages).ravel()

    def vectorize_meds_data(
        self,
        sample: str,
        strategy: str = "per-row",
    ):
        """
        1) split data into static and csv
        2) split csvs into rows
        3) remove csv
        """

        if strategy == "per-row":
            # 1) split data into static and csv 2) split csvs into rows  3) remove csv
            static_data = sample.split("<event>")[0].strip()
            dynamic_data = sample.split("<event>")[1].split("</event>")[0]

            static_vector = self.embedding_model.encode(
                static_data, convert_to_tensor=True, show_progress_bar=False
            )

            # Process CSV rows
            csv_rows = [
                row.strip() for row in dynamic_data.strip().split("\n") if row.strip()
            ]
            if len(csv_rows) > 0:
                row_vectors = self.embedding_model.encode(
                    csv_rows, convert_to_tensor=True, show_progress_bar=False
                )
                # Concatenate static and dynamic
                vectors = torch.cat([static_vector.unsqueeze(0), row_vectors], dim=0)
            else:
                vectors = static_vector.unsqueeze(0)

        elif strategy == "naive":
            # embed the whole string
            vectors = self.embedding_model.encode(
                sample, convert_to_tensor=True, show_progress_bar=False
            ).unsqueeze(0)
        elif strategy == "tokenize":
            if isinstance(sample, list):
                sample = "\n".join(sample)
            assert self.tokenizer is not None
            vectors = self.tokenizer(
                sample,
                truncation=True,
                padding=self.padding,
                max_length=self.max_sequence_length,
                return_tensors="pt",
            )
        else:
            raise NotImplementedError

        return vectors

    def __getitem__(self, idx: int):
        """ """
        sample = self.sequences[idx]
        label = self.labels[idx]

        if self.sample_weights is None:
            sample_weight = torch.tensor([1.0])
        else:
            sample_weight = torch.tensor(self.sample_weights[sample])

        # print("\nSAMPLE", type(sample))

        output = {}

        if isinstance(sample, str):
            output = self.vectorize_meds_data(
                sample, strategy="tokenize" if self.tokenizer is not None else "per-row"
            )
            output.update(
                {
                    "labels": torch.tensor(label, dtype=torch.float32),
                    "sample_weight": sample_weight,
                }
            )
            # assert all values are tensors
            output = {k: v.reshape(-1) for k, v in output.items()}
            return output
        elif isinstance(sample, dict):
            print("input_ids", sample["input_ids"].shape)
            # print("label", torch.tensor(label, dtype=torch.float32), torch.tensor(label, dtype=torch.float32).shape)
            output = {
                "input_embeddings": sample["input_ids"].squeeze(0),
                "attention_mask": sample["attention_mask"].squeeze(0),
                "labels": torch.tensor(label, dtype=torch.float32),
                "sample_weight": sample_weight,
            }
            # sample.update({"labels": torch.tensor(label, dtype=torch.float32),})
            return output

        else:
            vectors = torch.tensor(sample).float()

        # print("vectors", vectors.shape)
        assert len(self.sequences) == len(self.labels), (
            f"There are {len(self.sequences)} sequences, but {len(self.labels)} labels"
        )
        assert len(vectors) <= self.max_sequence_length, (
            f"There are {len(vectors)} vetors, but the max_sequence_length is {self.max_sequence_length}"
        )

        if self.padding is not None:
            if self.padding == "max_length":
                mask = torch.zeros(int(self.max_sequence_length)).float()
                mask[: len(vectors)] = 1.0

                # print("mask done", torch.mean(mask))

                new_vectors = torch.zeros(
                    (int(self.max_sequence_length), int(vectors.shape[1]))
                ).float()
                new_vectors[: int(len(vectors))] = vectors
                return {
                    "input_embeddings": new_vectors,
                    "attention_mask": mask,
                    "labels": torch.tensor(label, dtype=torch.float32),
                    "sample_weight": sample_weight,
                }
            else:
                raise NotImplementedError

        return {
            "input_embeddings": vectors,
            "labels": torch.tensor(label, dtype=torch.float32),
            "sample_weight": sample_weight,
        }


# lightning module for training the classifier
class ClassifierLightningModule(ptl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        epsilon: Optional[float] = None,
        delta: Optional[float] = None,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        max_epochs: int = 1,
    ):
        """
        See the example in https://github.com/meta-pytorch/opacus/blob/main/examples/mnist_lightning.py
        """
        super(ClassifierLightningModule, self).__init__()
        self.model = model
        self.learning_rate = learning_rate
        # self.criterion = nn.CrossEntropyLoss() # binary cross entropy
        self.criterion = nn.MSELoss()  # for regression tasks

        self.epsilon = epsilon
        self.delta = delta
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        if self.epsilon is not None:
            self.privacy_engine = PrivacyEngine()
        else:
            self.privacy_engine = None

        self.max_epochs = max_epochs  # only needed for DP budget calculations

    def forward(self, input_embeddings, attention_mask=None):
        return self.model(input_embeddings, attention_mask)

    def training_step(self, batch, batch_idx):
        input_embeddings = batch["input_embeddings"]
        attention_mask = batch.get("attention_mask", None)
        labels = batch["labels"]
        logits = self(input_embeddings, attention_mask)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        input_embeddings = batch["input_embeddings"]
        attention_mask = batch.get("attention_mask", None)
        labels = batch["labels"]
        logits = self(input_embeddings, attention_mask)
        loss = self.criterion(logits, labels)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self) -> None:
        # Logging privacy spent: (epsilon, delta)
        if self.privacy_engine is not None:
            epsilon = self.privacy_engine.get_epsilon(self.delta)
            self.log("epsilon", epsilon, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(
            self.parameters(), lr=self.learning_rate, momentum=0
        )

        if self.epsilon is not None:
            # data_loader = (
            #     # soon there will be a fancy way to access train dataloader,
            #     # see https://github.com/PyTorchLightning/pytorch-lightning/issues/10430
            #     self.trainer._data_connector._train_dataloader_source.dataloader()
            # )
            self.trainer.fit_loop.setup_data()
            data_loader = self.trainer.train_dataloader

            # transform (model, optimizer, dataloader) to DP-versions
            if hasattr(self, "dp"):
                self.dp["model"].remove_hooks()
            dp_model, optimizer, criterion, dataloader = (
                self.privacy_engine.make_private(
                    module=self,
                    optimizer=optimizer,
                    data_loader=data_loader,
                    target_delta=self.delta,
                    target_epsilon=self.epsilon,
                    epochs=self.max_epochs,
                    noise_multiplier=self.noise_multiplier,
                    max_grad_norm=self.max_grad_norm,
                    poisson_sampling=isinstance(data_loader, DPDataLoader),
                    criterion=torch.nn.MSELoss(),
                    grad_sample_mode="ghost",
                )
            )

            # model_gc, optimizer_gc, criterion_gc, train_dataloader = privacy_engine.make_private_with_epsilon(
            #         module=model,
            #         optimizer=optimizer,
            #         data_loader=train_dataloader,
            #         target_delta=delta,
            #         target_epsilon=cfg.training.epsilon,
            #         epochs=cfg.training.max_epochs,
            #         max_grad_norm=MAX_GRAD_NORM,
            #         criterion=criterion,
            #         grad_sample_mode="ghost",
            #     )

            self.dp = {"model": dp_model}
            self.criterion = criterion

        return optimizer


def load_data(config_data_path: str) -> pl.DataFrame:
    """
    handle the polars loading or textfile loading cases
    """
    # Load the data
    if "parquet" in config_data_path:
        print("Loading data from parquet files...")
        training_data = pl.read_parquet(config_data_path)
        print(training_data.columns)
    else:
        assert "*" in config_data_path, (
            "If not loading from parquet, train_data_path must contain a wildcard for polars to read multiple files."
        )
        training_data = sorted(glob.glob(config_data_path, recursive=True))
        individual_ids = [
            os.path.basename(path).strip(".txt") for path in training_data
        ]
        if len(training_data) < 15000:
            individual_data = []
            for filename in tqdm(
                training_data, total=len(training_data), desc="loading from txt"
            ):
                with open(filename, "r") as f:
                    individual_data.append(f.read())  # read the file as a string
            training_data = pl.DataFrame(
                {"patient_id": individual_ids, "sequence": individual_data}
            )
        else:
            # use multiprocessing
            # with Pool(-1) as p:
            #     individual_data = list(tqdm(p.imap(_read, training_data), total=len(training_data)))
            individual_data = process_map(_read, training_data, max_workers=8)
            training_data = pl.DataFrame(
                {"patient_id": individual_ids, "sequence": individual_data}
            )

        return training_data


def _read(fn):
    """
    picklable read function
    """
    with open(fn, "r") as f:
        return f.read()


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="downstream_config"
)
@track_emissions()
def main(cfg: OmegaConf):
    classifier(cfg)


def safe_collate(batch):
    if not batch:
        return {}
    result = {}
    for key in batch[0].keys():
        vals = [item[key] for item in batch]
        result[key] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else vals
    return result


def classifier(
    cfg: OmegaConf, train_dataset=None, test_dataset=None, sample_weights=None
):
    """
    Main training function for classifier evaluation.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg.task.output_dir, exist_ok=True)

    # save cfg to cfg.task.output_dir
    OmegaConf.save(cfg, os.path.join(cfg.task.output_dir, "config.yaml"))

    print(f"Loading embedding model: {cfg.model.embedding_model_name}")
    embedding_model = SentenceTransformer(
        cfg.model.embedding_model_name, model_kwargs={"torch_dtype": "float16"}
    )
    embedding_model.to(device)
    # embedding_dim = embedding_model.get_sentence_embedding_dimension()
    embedding_dim = embedding_model.get_embedding_dimension()

    tokenizer = None
    if cfg.model.name is not None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

    if not (cfg.training.test):
        print("Training classifier on downstream task with config:")
        print(OmegaConf.to_yaml(cfg))

        # Load the data

        if train_dataset is None:
            training_data = load_data(cfg.data.train_data_path)
            print("Loaded training data")

            train_dataset = MEDSClassifcationDataset(
                sequences=training_data["sequence"].to_list(),
                embedding_model=embedding_model,
                setting=cfg.task.setting,
                padding=cfg.model.padding,
                tokenizer=tokenizer,
                max_sequence_length=cfg.model.max_sequence_length,
            )
            # preprocess the data to extract the labels for classification
            train_dataset.extract_labels(
                cfg.task,
                truncate_ragged_lines=True,
                strategy="tokenize" if tokenizer is not None else "embed_events",
            )  # these should happen on GPU

            print("Train class balance", np.mean(train_dataset.labels))
            # raise
            # return

        validation_data = load_data(cfg.data.validation_data_path)
        print("Loaded validation data")
        validation_dataset = MEDSClassifcationDataset(
            sequences=validation_data["sequence"].to_list(),
            embedding_model=embedding_model,
            setting=cfg.task.setting,
            padding=cfg.model.padding,
            tokenizer=tokenizer,
            max_sequence_length=cfg.model.max_sequence_length,
        )

        validation_dataset.extract_labels(
            cfg.task,
            truncate_ragged_lines=True,
            strategy="tokenize" if tokenizer is not None else "embed_events",
        )

        num_classes = train_dataset.num_classes

        # we should be able to delete the embedding model now.
        if cfg.model.name is None:
            model = SimpleClassifier(
                embedding_dim=embedding_dim,
                hidden_dim=cfg.model.hidden_dim,
                num_classes=num_classes,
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

        if False:
            lightning_module = ClassifierLightningModule(
                model=model,
                learning_rate=cfg.training.learning_rate,
                epsilon=cfg.training.epsilon,
                delta=1 / len(train_dataset),
                max_grad_norm=0.1,
                noise_multiplier=1.0,
                max_epochs=cfg.training.max_epochs,  # only needed in the DP case to calculate privacy budget across multiple epochs
            )

            # pytorch lightning
            if cfg.training.epsilon is not None:
                # use callbacks
                model_saving = ModelCheckpoint(cfg.task.output_dir)
                trainer = ptl.Trainer(
                    max_epochs=cfg.training.max_epochs,
                    callbacks=[model_saving],
                    accelerator="auto",
                    precision=32,  # for dp SGD we need to use 32 bit precision
                    devices=1 if torch.cuda.is_available() else None,
                    log_every_n_steps=50,
                    num_sanity_val_steps=2,  # Run 2 validation batches before training
                    enable_model_summary=False,
                )

                train_dataloader = DataLoader(
                    train_dataset,
                    batch_size=cfg.training.batch_size,
                    shuffle=True,
                    num_workers=cfg.training.num_workers,
                )
                train_dataloader = DPDataLoader.from_data_loader(
                    train_dataloader, distributed=False
                )
                # lightning_train_module = ptl.LightningDataModule(train_dataloader)
                # dp_data = DPLightningDataModule(lightning_train_module)

                # help(DPLightningDataModule)
                # input()
                trainer.fit(lightning_module, train_dataloaders=train_dataloader)

            else:
                # no dp
                # callbacks
                early_stopping = EarlyStopping(
                    monitor="val_loss",
                    patience=cfg.training.early_stopping_patience,
                    mode="min",
                )
                model_saving = ModelCheckpoint(
                    cfg.task.output_dir, monitor="val_loss", mode="min", save_top_k=1
                )

                trainer = ptl.Trainer(
                    max_epochs=cfg.training.max_epochs,
                    callbacks=[early_stopping, model_saving],
                    accelerator="auto",
                    precision=cfg.training.precision,  # for dp SGD we need to use 32 bit precision
                    devices=1 if torch.cuda.is_available() else None,
                    log_every_n_steps=50,
                    num_sanity_val_steps=2,  # Run 2 validation batches before training
                )

                trainer.fit(
                    lightning_module,
                    train_dataloaders=DataLoader(
                        train_dataset,
                        batch_size=cfg.training.batch_size,
                        shuffle=True,
                        num_workers=cfg.training.num_workers,
                    ),
                    val_dataloaders=DataLoader(
                        validation_dataset,
                        batch_size=1,
                        num_workers=cfg.training.num_workers,
                    ),
                )

            # load the best model and evaluate on the validation set
            best_model_path = model_saving.best_model_path
            best_model = ClassifierLightningModule.load_from_checkpoint(
                best_model_path, model=model, weights_only=True
            )
            best_model.to(device)
            torch.save(
                best_model.model.state_dict(),
                os.path.join(cfg.task.output_dir, "best_model.pt"),
            )

        else:
            # regular pytorch training loop
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=cfg.training.batch_size,
                shuffle=True,
                num_workers=cfg.training.num_workers,
            )
            if cfg.training.epsilon is not None:
                train_dataloader = DPDataLoader.from_data_loader(
                    train_dataloader, distributed=False
                )
            valid_dataloader = DataLoader(
                validation_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=cfg.training.num_workers,
                drop_last=False,
            )
            early_stopping = (0, None)  # epoch, loss
            # criterion = torch.nn.MSELoss()  # assuming regression
            if cfg.training.loss_function == "BCEWithLogitsLoss":
                criterion = nn.BCEWithLogitsLoss(
                    reduction="none"
                    if train_dataset.sample_weights is not None
                    else "mean"
                )
            else:
                raise ValueError
            # optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate)
            # we need SGD
            optimizer = torch.optim.SGD(
                model.parameters(), lr=cfg.training.learning_rate
            )

            if cfg.training.epsilon is not None:
                # set up the privacy engine for DP-SGD
                privacy_engine = PrivacyEngine()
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

                train_dataloader.collate_fn = safe_collate  # ← workaround applied here https://github.com/meta-pytorch/opacus/issues/743

            else:
                model_gc = model
                optimizer_gc = optimizer
                criterion_gc = criterion


            epoch_iterator = trange(cfg.training.max_epochs, desc="epoch", leave=True)
            for epoch in epoch_iterator:
                # training
                model_gc.train()
                optimizer_gc.zero_grad()
                batch_iterator = tqdm(
                    enumerate(train_dataloader),
                    total=len(train_dataloader),
                    leave=False,
                )
                for batch_num, batch in batch_iterator:
                    if not batch:
                        continue  # part of workaround for https://github.com/meta-pytorch/opacus/issues/743
                    if "input_embeddings" in batch.keys():
                        if batch["input_embeddings"].shape[0] == 0:
                            continue
                    batch = {k: v.to(device) for k, v in batch.items()}
                    # input_embeddings = batch["input_embeddings"]
                    # attention_mask = batch.get("attention_mask", None)
                    labels = batch.pop("labels")
                    sw = batch.pop("sample_weight")
                    del sw  # we do not need to apply during training
                    # print(batch["input_ids"].shape)
                    # logits = model_gc(input_embeddings, attention_mask)
                    logits = model_gc(**batch)

                    if not (isinstance(logits, torch.Tensor)):
                        # print(logits)
                        logits = logits.logits

                    loss = criterion_gc(logits.squeeze(), labels.squeeze())
                    if train_dataset.sample_weights is not None:
                        loss = torch.mean(loss * sw)  # multiply the per sample weights
                    loss.backward()
                    # todo, gradient accumulation?
                    optimizer_gc.step()
                    optimizer_gc.zero_grad()

                    batch_iterator.set_description(f"{loss.cpu().data.numpy()}")

                if cfg.training.epsilon is not None:
                    # we are doing DP so no early stopping
                    # print(model_gc._module.state_dict())
                    torch.save(
                        model_gc._module.state_dict(),
                        os.path.join(cfg.task.output_dir, "best_model.pt"),
                    )
                    e = privacy_engine.get_epsilon(delta)
                    epoch_iterator.set_description(f"epsilon: {e}")
                    continue

                model_gc.eval()
                validation_losses = []
                valid_batch_iterator = tqdm(
                    valid_dataloader,
                    total=len(valid_dataloader),
                    desc="Validation",
                    leave=False,
                )
                for batch in valid_batch_iterator:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    # print(len(valid_batch_iterator))
                    # print(batch)
                    # input_embeddings = batch["input_embeddings"].to(device)
                    # attention_mask = batch.get("attention_mask", None)
                    labels = batch.pop("labels")
                    batch.pop("sample_weight", None)
                    # if attention_mask is not None:
                    #     attention_mask = attention_mask.to(device)
                    # print(input_embeddings.shape) # 1, 512, 384
                    with torch.no_grad():
                        # logit = model_gc(input_embeddings, attention_mask)
                        logit = model_gc(**batch)

                    if not (isinstance(logit, torch.Tensor)):
                        logit = logit.logits

                    val_loss = torch.mean(
                        criterion_gc(logit.squeeze(), labels.squeeze())
                    )
                    validation_losses.append(val_loss.cpu().data.numpy())

                epoch_val_loss = np.sum(validation_losses)

                if early_stopping[1] is None:
                    early_stopping = (epoch, epoch_val_loss)
                    epoch_iterator.set_description(
                        f"best epoch: {epoch}; val_loss {epoch_val_loss}"
                    )
                    # save in a format that can be easily evaluated by the evaluation script
                    torch.save(
                        model_gc.state_dict(),
                        os.path.join(cfg.task.output_dir, "best_model.pt"),
                    )
                elif epoch_val_loss <= early_stopping[1]:
                    early_stopping = (epoch, epoch_val_loss)
                    epoch_iterator.set_description(
                        f"best epoch: {epoch}; val_loss {epoch_val_loss}"
                    )
                    # save in a format that can be easily evaluated by the evaluation script
                    torch.save(
                        model_gc.state_dict(),
                        os.path.join(cfg.task.output_dir, "best_model.pt"),
                    )
                else:
                    if (
                        epoch - early_stopping[0]
                        >= cfg.training.early_stopping_patience
                    ):
                        break

    else:
        # testing mode - load the model and evaluate on the validation set
        print("Testing classifier on downstream task with config:")
        print(OmegaConf.to_yaml(cfg))

        assert os.path.exists(os.path.join(cfg.task.output_dir, "best_model.pt")), (
            "Best model not found. Please train the model before testing."
        )

        testing_data = load_data(cfg.data.test_data_path)

        # test_sequences = testing_data["sequence"].to_list()
        test_sequences = (
            testing_data.select(pl.col("patient_id"), pl.col("sequence"))
            .to_numpy()
            .tolist()
        )  # make sure to keep patient ids for evaluation
        test_sequences = [
            (str(patient_id), sequence) for patient_id, sequence in test_sequences
        ]  # make sure patient ids are strings

        if test_dataset is None:
            test_dataset = MEDSClassifcationDataset(
                sequences=test_sequences,
                embedding_model=embedding_model,
                setting=cfg.task.setting,
                padding=cfg.model.padding,
                max_sequence_length=cfg.model.max_sequence_length,
            )
            test_dataset.extract_labels(
                cfg.task,
                truncate_ragged_lines=True,
                strategy="tokenize" if tokenizer is not None else "embed_events",
            )
            print("Test class balance", np.mean(test_dataset.labels))
            # raise
        else:
            test_sequences = test_dataset.sequences
        num_classes = test_dataset.num_classes

        test_dataloader = DataLoader(
            test_dataset, batch_size=1, shuffle=False, num_workers=0
        )
        model = SimpleClassifier(
            embedding_dim=embedding_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_classes=num_classes,
            pooling=cfg.model.pooling,
            dropout=cfg.model.dropout,
        )

        model.load_state_dict(
            torch.load(os.path.join(cfg.task.output_dir, "best_model.pt"))
        )
        model.to(device)
        model.eval()

        logits = []
        iterator = tqdm(
            test_dataloader, total=len(test_dataloader), desc="Evaluating on test set"
        )
        for batch in iterator:
            batch = {k: v.to(device) for k, v in batch.items()}
            # input_embeddings = batch["input_embeddings"].to(device)
            # attention_mask = batch.get("attention_mask", None)
            # if attention_mask is not None:
            #     attention_mask = attention_mask.to(device)

            labels = batch.pop("labels")
            batch.pop("sample_weight", None)
            with torch.no_grad():
                logit = model(**batch)

            if not (isinstance(logit, torch.Tensor)):
                logit = logit.logits

            logits.append(float(logit.cpu().numpy().squeeze()))

        logits = np.asarray(logits).astype(float).squeeze()

        if cfg.training.loss_function == "BCEWithLogitsLoss":
            if num_classes == 1:
                logits = (
                    torch.nn.functional.sigmoid(torch.tensor(logits)).cpu().data.numpy()
                )
            elif num_classes > 1:
                logits = (
                    torch.nn.functional.softmax(
                        torch.tensor(logits),
                        dim=1,
                    )
                    .cpu()
                    .data.numpy()
                )
            else:
                raise ValueError
        else:
            raise ValueError

        true_labels = np.asarray(test_dataset.labels).astype(float).squeeze()
        assert len(logits) == len(true_labels)
        assert max(logits) <= 1
        assert min(logits) >= 0

        # save in format: patient_id, true_label, logits
        results = pl.DataFrame(
            {
                "patient_id": test_dataset.patient_ids,
                "true_label": true_labels,
                "logits": logits,
            }
        )

        # results.write_csv(
        #     os.path.join(cfg.task.output_dir, "test_results.csv")
        # )  # private data must be written to the RSL server

        print(logits.min(), logits.max())

        print("MSE", sklearn.metrics.mean_squared_error(true_labels, logits))
        if np.allclose(true_labels, true_labels.astype(int)):
            # apply theshold to logits
            logits = torch.sigmoid(torch.tensor(logits)).cpu().data.numpy()
            # do all the classification reporting
            print(
                "AUROC",
                "epsilon" + str(cfg.training.epsilon)
                if cfg.training.epsilon is not None
                else "",
                sklearn.metrics.roc_auc_score(true_labels, logits),
            )
            print(
                "AUPRC",
                "epsilon" + str(cfg.training.epsilon)
                if cfg.training.epsilon is not None
                else "",
                sklearn.metrics.average_precision_score(true_labels, logits),
            )
            print(
                "accuracy",
                "epsilon" + str(cfg.training.epsilon)
                if cfg.training.epsilon is not None
                else "",
                sklearn.metrics.accuracy_score(true_labels, logits > 0.5),
            )

        # disagreggated
        results = results.with_columns(pl.Series(test_dataset.sex).alias("sex"))
        results = results.with_columns(
            pl.Series((np.asarray(test_dataset.age) >= 67).astype(float)).alias("age")
        )

        results.write_csv(os.path.join(cfg.task.output_dir, "results.csv"))

        median_age = results.select("age").median().to_series().to_numpy()
        return results


if __name__ == "__main__":
    main()