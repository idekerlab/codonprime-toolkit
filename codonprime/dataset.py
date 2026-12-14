"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21
"""

import os
from itertools import cycle
from copy import deepcopy

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .utilities import *
from .data_preprocess import *

from typing import Optional, List, Dict, Union


# =============================================================
# PyTorch dataset
# =============================================================

class PEDataTensor(Dataset):
    """
    PyTorch dataset wrapper for CodonPrime model inputs.
    Handles both training (with labels) and inference (without labels).
    """

    def __init__(
        self,
        X_init_nucl,
        X_init_proto,
        X_init_pbs,
        X_init_rt,
        X_mut_nucl,
        X_mut_pbs,
        X_mut_rt,
        seqlevel_feat,
        seqlevel_feat_colnames,
        y_score,
        x_init_len,
        x_mut_len,
        indx_seqid_map,
    ):

        # Store sequence tensors

        self.X_init_nucl = X_init_nucl
        self.X_init_proto = X_init_proto
        self.X_init_pbs = X_init_pbs
        self.X_init_rt = X_init_rt

        self.X_mut_nucl = X_mut_nucl
        self.X_mut_pbs = X_mut_pbs
        self.X_mut_rt = X_mut_rt

        # Sequence-level features

        self.seqlevel_feat = seqlevel_feat
        self.seqlevel_feat_colnames = seqlevel_feat_colnames

        # Labels may be None for inference

        self.y_score = y_score

        # Sequence lengths

        self.x_init_len = torch.tensor(x_init_len).long()
        self.x_mut_len = torch.tensor(x_mut_len).long()

        # ID mapping and sample count

        self.indx_seqid_map = indx_seqid_map
        self.seq_ids = list(indx_seqid_map.values())

        self.num_samples = self.X_init_nucl.size(0)

    def __len__(self):

        return self.num_samples

    def __getitem__(self, idx):
        """
        Return tensors in the exact order CodonPrime expects.

        Training:
            Includes y_score, sample index and sequence ID.

        Inference:
            Includes sequence ID without y_score.
        """

        if self.y_score is not None:

            return (
                self.X_init_nucl[idx],
                self.X_init_proto[idx],
                self.X_init_pbs[idx],
                self.X_init_rt[idx],
                self.X_mut_nucl[idx],
                self.X_mut_pbs[idx],
                self.X_mut_rt[idx],
                self.x_init_len[idx],
                self.x_mut_len[idx],
                self.seqlevel_feat[idx],
                self.y_score[idx],
                idx,
                self.seq_ids[idx],
            )

        else:

            return (
                self.X_init_nucl[idx],
                self.X_init_proto[idx],
                self.X_init_pbs[idx],
                self.X_init_rt[idx],
                self.X_mut_nucl[idx],
                self.X_mut_pbs[idx],
                self.X_mut_rt[idx],
                self.x_init_len[idx],
                self.x_mut_len[idx],
                self.seqlevel_feat[idx],
                self.seq_ids[idx],
            )


# =============================================================
# Partitioned dataset
# =============================================================

class PartitionDataTensor(Dataset):

    def __init__(
        self,
        pe_datatensor,
        partition_ids,
        dsettype,
        run_num
    ):

        self.pe_datatensor = pe_datatensor
        self.partition_ids = partition_ids
        self.dsettype = dsettype
        self.run_num = run_num

        self.num_samples = len(self.partition_ids[:])

    def __getitem__(self, indx):

        target_id = self.partition_ids[indx]

        return self.pe_datatensor[target_id]

    def __len__(self):

        return self.num_samples


def extend_matrix(mat, ext_mat_shape, fill_val):

    assert len(mat.shape) == 2

    ext_mat = torch.full(ext_mat_shape, fill_val)

    return torch.cat([mat, ext_mat], axis=1)


# =============================================================
# Sequence-level feature normalization
# =============================================================

class SeqFeatNormalizer:
    """Normalize ordered continuous features with a fitted sklearn scaler.

    scaler_mode='fit': fit on the supplied dataframe (training data only).
    scaler_mode='reuse': transform using an existing fitted scaler; never fit.
    If omitted, a supplied normalizer_dict selects reuse; otherwise fit.

    normalize_opt: 'standardize' (default for fit), 'minmax', or 'max'.
    In reuse mode the saved scaler type is inferred if normalize_opt is None.
    A legacy 'none' option is available only for raw features in fit mode.
    """

    SCALER_TYPES = {
        "standardize": StandardScaler,
        "minmax": MinMaxScaler,
        "max": MaxAbsScaler,
    }

    def __init__(
        self,
        feature_list: Optional[List[str]] = None,
        normalizer_dict: Optional[Dict[str, object]] = None,
        scaler_mode: Optional[str] = None
    ):

        self.scaler_mode = (
            scaler_mode if scaler_mode is not None
            else ("reuse" if normalizer_dict is not None else "fit")
        )
        if self.scaler_mode not in {"fit", "reuse"}:
            raise ValueError("scaler_mode must be 'fit' or 'reuse'.")
        if self.scaler_mode == "fit" and normalizer_dict is not None:
            raise ValueError("Do not supply a fitted scaler in fit mode.")
        if self.scaler_mode == "reuse" and not normalizer_dict:
            raise ValueError("Reuse mode requires a nonempty fitted normalizer_dict.")
        self.normalizer_dict = deepcopy(normalizer_dict) if normalizer_dict is not None else {}
        self.explicit_feature_list = feature_list is not None
        self.normalize_opt = None

        self.default_groups = {

            "length_norm": [
                "Correction_Length",
                "Correction_Length_effective",
                "RToverhanglength",
                "RTlength",
                "PBSlength",
                "extlength",
                "RToverhangmatches"
            ],

            "mfe_norm": [
                "MFE_1",
                "MFE_2",
                "MFE_3",
                "MFE_4",
                "MFE_8",
                "MFE_9",
                "MFE_10"
            ],

            "mt_norm": [
                "Tm_PBS",
                "Tm_RTT",
                "Tm_ext",
                "Tm_RToverhang"
            ],

            "mt_addendum_norm": [
                "Tm1",
                "Tm2",
                "Tm2new",
                "Tm3",
                "Tm4",
                "TmD"
            ],

            "basecount_norm": [
                "nGC_PBS",
                "nGC_RTT",
                "nGC_ext",
                "nGC_RToverhang",
                "fGC_PBS",
                "fGC_RTT",
                "fGC_ext",
                "fGC_RToverhang"
            ],

            "spcas9_norm": [
                "DeepSpCas9_score"
            ]
        }

        if feature_list is not None:

            self.feature_list = list(feature_list)
            if not self.feature_list or len(set(self.feature_list)) != len(self.feature_list):
                raise ValueError("feature_list must be nonempty and contain unique feature names.")

        else:

            self.feature_list = [
                col
                for group in self.default_groups.values()
                for col in group
            ]

    def normalize_cont_cols(
        self,
        df: pd.DataFrame,
        normalize_opt: Optional[str] = None,
        suffix: str = "_norm"
    ) -> List[str]:
        """Fit or transform, keeping the original feature order."""
        normalize_opt = normalize_opt.lower() if normalize_opt is not None else None
        if normalize_opt not in {None, "none", *self.SCALER_TYPES}:
            raise ValueError(f"Unknown normalization option: {normalize_opt}")

        missing = [col for col in self.feature_list if col not in df.columns]
        if missing and self.explicit_feature_list:
            raise ValueError(f"Missing required continuous features: {missing}")
        valid_cols = [col for col in self.feature_list if col in df.columns]
        if not valid_cols:
            raise ValueError("No continuous features found to normalize.")
        if not df.columns.is_unique:
            raise ValueError("Duplicate input dataframe column names.")

        if normalize_opt == "none":
            if self.scaler_mode == "reuse":
                raise ValueError("Cannot bypass a fitted scaler in reuse mode.")
            self.normalize_opt = "none"
            return self.use_raw_cont_cols(df, suffix="_raw")

        raw_features = df[valid_cols]
        if not np.isfinite(raw_features.to_numpy(dtype=float)).all():
            raise ValueError("Non-finite raw continuous features.")
        scaler_key = "_".join(valid_cols)

        if self.scaler_mode == "fit":
            self.normalize_opt = normalize_opt or "standardize"
            scaler = self.SCALER_TYPES[self.normalize_opt]()
            scaler.fit(raw_features)
            self.normalizer_dict[scaler_key] = scaler
            print(f"--- Fit new {self.normalize_opt} scaler ---")
        else:
            if scaler_key not in self.normalizer_dict:
                raise KeyError("Saved scaler does not match the ordered feature_list; refusing to fit.")
            scaler = self.normalizer_dict[scaler_key]
            self.normalize_opt = next((name for name, cls in self.SCALER_TYPES.items()
                                       if isinstance(scaler, cls)), None)
            if self.normalize_opt is None:
                raise TypeError(f"Unsupported saved scaler type: {type(scaler).__name__}")
            if normalize_opt is not None and normalize_opt != self.normalize_opt:
                raise ValueError("Requested normalization type differs from the saved scaler.")
            if getattr(scaler, "n_features_in_", None) != len(valid_cols):
                raise ValueError("Saved scaler is unfitted or has the wrong feature dimension.")
            if hasattr(scaler, "feature_names_in_") and list(scaler.feature_names_in_) != valid_cols:
                raise ValueError("Saved scaler feature order mismatch.")
            print(f"--- Reuse fitted {self.normalize_opt} scaler (transform only) ---")

        norm_values = scaler.transform(raw_features)
        if not np.isfinite(norm_values).all():
            raise ValueError("Non-finite normalized continuous features.")
        normed_cols = [col + suffix for col in valid_cols]
        df[normed_cols] = norm_values
        return normed_cols

    def use_raw_cont_cols(
        self,
        df: pd.DataFrame,
        suffix: str = "_raw"
    ) -> List[str]:

        raw_cols = []

        for col in self.feature_list:

            if col in df.columns:

                new_col = col + suffix

                df[new_col] = df[col]

                raw_cols.append(new_col)

        return raw_cols


# =============================================================
# Original PRIDICT-style normalization
# =============================================================

class MinMaxNormalizer:

    def __init__(
        self,
        include_MFE=True,
        include_addendumfeat=True,
        normalizer_dict=None
    ):

        self.length_norm = [
            "Correction_Length",
            "Correction_Length_effective",
            "RToverhangmatches",
            "RToverhanglength",
            "RTlength",
            "PBSlength"
        ]

        self.mfe_norm = [
            "MFE_protospacer",
            "MFE_protospacer_scaffold",
            "MFE_extension",
            "MFE_extension_scaffold",
            "MFE_protospacer_extension_scaffold",
            "MFE_rt",
            "MFE_pbs"
        ]

        self.mt_norm = [
            "RTmt",
            "RToverhangmt",
            "PBSmt",
            "protospacermt",
            "extensionmt",
            "original_base_mt",
            "edited_base_mt"
        ]

        self.mt_addendum_norm = [
            "Tm1",
            "Tm2",
            "Tm2new",
            "Tm3",
            "Tm4",
            "TmD"
        ]

        self.basecount_norm = [
            "nGCcnt1",
            "nGCcnt2",
            "nGCcnt3",
            "fGCcont1",
            "fGCcont2",
            "fGCcont3"
        ]

        if normalizer_dict:

            self.normalizer_dict = normalizer_dict

        if include_addendumfeat:

            self.normalizer_info_minmax = [
                (self.length_norm, 0., 50.),
                (self.mfe_norm, -120., 0.),
                (self.mt_norm, 0., 200.),
                (self.mt_addendum_norm, 0., 200.),
                (self.basecount_norm, 0., 100.)
            ]

            self.normalizer_info_max = [
                (self.length_norm, 50.),
                (self.mfe_norm, 120.),
                (self.mt_norm, 200.),
                (self.mt_addendum_norm, 200.),
                (self.basecount_norm, 100.)
            ]

        else:

            self.normalizer_info_minmax = [
                (self.length_norm, 0., 50.),
                (self.mfe_norm, -120., 0.),
                (self.mt_norm, 0., 200.)
            ]

            self.normalizer_info_max = [
                (self.length_norm, 50.),
                (self.mfe_norm, 120.),
                (self.mt_norm, 200.)
            ]

        if not include_MFE:

            self.normalizer_info_minmax = (
                self.normalizer_info_minmax[:1]
                + self.normalizer_info_minmax[2:]
            )

            self.normalizer_info_max = (
                self.normalizer_info_max[:1]
                + self.normalizer_info_max[2:]
            )

        self.colnames = self.get_colnames()

    def get_colnames(self):

        colnames = []

        for tup in self.normalizer_info_max:

            featnames, __ = tup

            colnames += featnames

        return colnames

    def normalize_cont_cols(
        self,
        df,
        normalize_opt="max",
        suffix=""
    ):

        if normalize_opt == "max":

            print("--- max normalization ---")

            return self.normalize_cont_cols_max(
                df,
                suffix=suffix
            )

        elif normalize_opt == "minmax":

            print("--- minmax normalization ---")

            return self.normalize_cont_cols_minmax(
                df,
                suffix=suffix
            )

        elif normalize_opt == "standardize":

            print("--- standardized normalization ---")

            return self.normalize_cont_cols_meanstd(
                df,
                suffix=suffix
            )

    def normalize_cont_cols_meanstd(
        self,
        df,
        suffix=""
    ):

        normalizer_info = self.normalizer_info_minmax

        cont_colnames = []

        for colgrp in normalizer_info:

            colnames, __, __ = colgrp

            for colname in colnames:

                m, std = self.normalizer_dict[colname]

                df[colname + suffix] = (
                    (df[colname] - m) / std
                )

                cont_colnames.append(
                    colname + suffix
                )

        return cont_colnames

    def normalize_cont_cols_minmax(
        self,
        df,
        suffix=""
    ):

        normalizer_info = self.normalizer_info_minmax

        cont_colnames = []

        for colgrp in normalizer_info:

            colnames, min_val, max_val = colgrp

            for colname in colnames:

                df[colname + suffix] = (
                    (df[colname] - min_val)
                    / (max_val - min_val)
                ).clip(
                    lower=0.,
                    upper=1.
                )

                cont_colnames.append(
                    colname + suffix
                )

        return cont_colnames

    def normalize_cont_cols_max(
        self,
        df,
        suffix=""
    ):

        normalizer_info = self.normalizer_info_max

        cont_colnames = []

        for colgrp in normalizer_info:

            colnames, max_val = colgrp

            for colname in colnames:

                df[colname + suffix] = (
                    df[colname] / max_val
                )

                cont_colnames.append(
                    colname + suffix
                )

        return cont_colnames


def get_seqlevel_featnames(
    suffix="_norm",
    include_nan_flags=True
):

    minmax_normalizer = MinMaxNormalizer()

    cont_colnames = minmax_normalizer.get_colnames()

    if suffix is None:

        norm_colnames = [
            f"{fname}" for fname in cont_colnames
        ]

    else:

        norm_colnames = [
            f"{fname}{suffix}"
            for fname in cont_colnames
        ]

    seqfeat_cols = norm_colnames[0:]

    if include_nan_flags:

        seqfeat_cols += [
            "original_base_mt_nan",
            "edited_base_mt_nan"
        ]

    return seqfeat_cols


# =============================================================
# UPDATED: Construct sequence tensors
# =============================================================

def create_datatensor(
    data_df,
    proc_seq_init_df,
    num_init_cols,
    proc_seq_mut_df,
    num_mut_cols,
    cont_cols,
    window=10,
    y_ref=[]
):
    """
    Construct aligned WT/MUT tensors with row-specific
    sequence cropping and right padding.

    Coordinate convention:
    - All region coordinates are 0-based and end-exclusive.
    - Sequence lengths include alignment gaps.
    - Sequence lengths exclude padding.
    - WT and MUT share the same crop origin for each sample.

    Nucleotide encoding:
        A = 0
        C = 1
        T = 2
        G = 3
        - = 4
        N/padding = 5

    Annotation encoding:
        0 = outside the annotated region
        1 = inside the annotated region
        2 = alignment gap

    Padding annotation:
        PBS = 2
        Protos / RT_init / RT_mut = 3
    """

    print("--- create_datatensor ---")

    # ---------------------------------------------------------
    # 1. Configuration
    # ---------------------------------------------------------

    max_length = 150

    blank_nucl_token = 5
    blank_pbs_annot_token = 2
    blank_annot_token = 3

    if len(data_df) == 0:

        raise ValueError(
            "Cannot construct tensors from an empty dataset."
        )

    if window < 0 or int(window) != window:

        raise ValueError(
            "window must be a nonnegative integer."
        )

    window = int(window)

    # ---------------------------------------------------------
    # 2. Ensure consistent sequence ID ordering
    # ---------------------------------------------------------

    seq_ids = data_df["seq_id"].to_numpy()

    if (
        not pd.Index(seq_ids).is_unique
        or pd.isna(seq_ids).any()
    ):

        raise ValueError(
            "data_df must have unique, nonmissing seq_id values."
        )

    def align_rows(frame):

        ids = pd.Index(frame["seq_id"])

        if (
            not ids.is_unique
            or len(ids) != len(seq_ids)
        ):

            raise ValueError(
                "Processed sequences must have one row per seq_id."
            )

        # Avoid unnecessary copying if already aligned

        if np.array_equal(
            ids.to_numpy(),
            seq_ids
        ):

            return frame

        order = ids.get_indexer(seq_ids)

        if (order < 0).any():

            raise ValueError(
                "Processed sequence IDs do not match data_df."
            )

        return frame.iloc[order].reset_index(drop=True)

    init_df = align_rows(proc_seq_init_df)
    mut_df = align_rows(proc_seq_mut_df)

    # ---------------------------------------------------------
    # 3. Validate sequence coordinates
    # ---------------------------------------------------------

    def integer_coordinates(series):

        values = series.to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or not (
                values == np.floor(values)
            ).all()
        ):

            raise ValueError(
                "Sequence coordinates must be finite integers."
            )

        return values.astype(np.int64)

    # ---------------------------------------------------------
    # 4. Determine shared WT/MUT crop starting positions
    # ---------------------------------------------------------

    core_start = integer_coordinates(
        init_df["start_seq"]
    )

    if "start_seq" in mut_df:

        mut_core_start = integer_coordinates(
            mut_df["start_seq"]
        )

        if not np.array_equal(
            core_start,
            mut_core_start
        ):

            raise ValueError(
                "WT and MUT start_seq coordinates differ."
            )

    crop_start = np.maximum(
        core_start - window,
        0
    )

    # ---------------------------------------------------------
    # 5. Determine actual sequence lengths
    # ---------------------------------------------------------

    def get_lengths(frame, seq_col, num_cols):

        core_end = integer_coordinates(
            frame["end_seq"]
        )

        actual_length = integer_coordinates(
            frame[seq_col].str.len()
        )

        # Validate sequence coordinates

        invalid = (
            (core_start < 0)
            | (core_end <= core_start)
            | (core_end > actual_length)
            | (actual_length > num_cols)
            | (core_end - crop_start > max_length)
        )

        if invalid.any():

            i = np.flatnonzero(invalid)[0]

            raise ValueError(
                f"Invalid sequence window for "
                f"seq_id={seq_ids[i]}"
            )

        # End-exclusive crop coordinates.
        # Never extend beyond the actual aligned sequence.

        crop_end = np.minimum.reduce([
            core_end + window,
            actual_length,
            crop_start + max_length
        ])

        # Count actual nucleotides and alignment gaps,
        # but exclude padding.

        sequence_length = crop_end - crop_start

        return sequence_length

    x_init_len = get_lengths(
        init_df,
        "wide_initial_target_align",
        num_init_cols
    )

    x_mut_len = get_lengths(
        mut_df,
        "wide_mutated_target_align",
        num_mut_cols
    )

    # ---------------------------------------------------------
    # 6. Determine common tensor width
    # ---------------------------------------------------------

    width = int(
        max(
            x_init_len.max(),
            x_mut_len.max()
        )
    )

    # Group samples by crop origin.
    # Avoid slow row-by-row DataFrame operations.

    groups = [
        (
            int(start),
            np.flatnonzero(
                crop_start == start
            )
        )
        for start in np.unique(crop_start)
    ]

    # ---------------------------------------------------------
    # 7. Build nucleotide and annotation tensors
    # ---------------------------------------------------------

    def build_tensor(
        frame,
        prefix,
        num_cols,
        lengths,
        pad_token
    ):

        source = frame[
            [
                f"{prefix}{i}"
                for i in range(num_cols)
            ]
        ].to_numpy()

        # Initialize all positions as padding

        output = np.full(
            (len(seq_ids), width),
            pad_token,
            dtype=np.int64
        )

        # Process samples sharing the same crop origin

        for start, rows in groups:

            ncopy = int(
                lengths[rows].max()
            )

            values = source[
                rows,
                start:start + ncopy
            ]

            valid = (
                np.arange(ncopy)[None, :]
                < lengths[rows, None]
            )

            # Validate nucleotide encoding.
            # Alignment gap token 4 is valid content.
            # Token 5 is reserved for padding.

            if prefix == "B":

                if not np.isin(
                    values[valid],
                    [0, 1, 2, 3, 4]
                ).all():

                    raise ValueError(
                        "Invalid/unknown nucleotide in retained "
                        "sequence; token 5 is reserved for padding."
                    )

            # Copy valid content and retain padding elsewhere

            output[rows, :ncopy] = np.where(
                valid,
                values,
                pad_token
            )

        return torch.from_numpy(output)

    # ---------------------------------------------------------
    # 8. Construct WT sequence tensors
    # ---------------------------------------------------------

    X_init_nucl = build_tensor(
        init_df,
        "B",
        num_init_cols,
        x_init_len,
        blank_nucl_token
    )

    X_init_proto = build_tensor(
        init_df,
        "Protos",
        num_init_cols,
        x_init_len,
        blank_annot_token
    )

    X_init_pbs = build_tensor(
        init_df,
        "PBS",
        num_init_cols,
        x_init_len,
        blank_pbs_annot_token
    )

    X_init_rt = build_tensor(
        init_df,
        "RT_init",
        num_init_cols,
        x_init_len,
        blank_annot_token
    )

    # ---------------------------------------------------------
    # 9. Construct MUT sequence tensors
    # ---------------------------------------------------------

    X_mut_nucl = build_tensor(
        mut_df,
        "B",
        num_mut_cols,
        x_mut_len,
        blank_nucl_token
    )

    X_mut_pbs = build_tensor(
        mut_df,
        "PBS",
        num_mut_cols,
        x_mut_len,
        blank_pbs_annot_token
    )

    X_mut_rt = build_tensor(
        mut_df,
        "RT_mut",
        num_mut_cols,
        x_mut_len,
        blank_annot_token
    )

    # ---------------------------------------------------------
    # 10. Sequence ID mapping
    # ---------------------------------------------------------

    indx_seqid_map = {
        i: seq_ids[i]
        for i in range(len(seq_ids))
    }

    # ---------------------------------------------------------
    # 11. Outcome labels
    # ---------------------------------------------------------

    if len(y_ref):

        ycols = [
            tcol for tcol in y_ref
            if tcol in data_df
        ]

        y_score = torch.from_numpy(
            data_df[ycols].values
        )

    else:

        y_score = None

    # ---------------------------------------------------------
    # 12. Sequence-level numerical features
    # ---------------------------------------------------------

    seqfeat_cols = list(cont_cols)

    # Preserve the original feature construction logic

    for colname in (
        "original_base_mt_nan",
        "edited_base_mt_nan"
    ):

        if colname in data_df:

            seqfeat_cols.append(colname)

    # Identify boolean columns

    bool_cols = (
        data_df[seqfeat_cols]
        .select_dtypes(include=["bool"])
        .columns.unique()
    )

    # Avoid modifying the original input DataFrame

    feature_data = data_df.copy(deep=False)

    feature_data[bool_cols] = (
        data_df[bool_cols].astype(int)
    )

    seqlevel_feat = torch.from_numpy(
        feature_data[seqfeat_cols].values
    )

    # ---------------------------------------------------------
    # 13. Construct PEDataTensor
    # ---------------------------------------------------------

    dtensor = PEDataTensor(
        X_init_nucl,
        X_init_proto,
        X_init_pbs,
        X_init_rt,
        X_mut_nucl,
        X_mut_pbs,
        X_mut_rt,
        seqlevel_feat,
        seqfeat_cols,
        y_score,
        x_init_len,
        x_mut_len,
        indx_seqid_map
    )

    return dtensor


# =============================================================
# Data partitioning
# =============================================================

def get_stratified_partitions(
    group_label,
    num_folds=5,
    valid_set_portion=0.1,
    random_state=42
):
    """
    Generate group-based train, validation and test partitions.
    """

    np.random.seed(random_state)

    gkf_trte = GroupKFold(
        n_splits=num_folds
    )

    gkf_trv = GroupShuffleSplit(
        n_splits=2,
        test_size=valid_set_portion,
        random_state=random_state
    )

    data_partitions = {}

    X = np.zeros(len(group_label))

    fold_num = 0

    for train_index, test_index in gkf_trte.split(
        X=X,
        y=None,
        groups=group_label
    ):

        x_tr = np.zeros(
            len(train_index)
        )

        y_tr = group_label[train_index]

        for tr_index, val_index in gkf_trv.split(
            X=x_tr,
            y=None,
            groups=y_tr
        ):

            tr_ids = train_index[tr_index]
            val_ids = train_index[val_index]

            data_partitions[fold_num] = {

                "train": tr_ids,
                "validation": val_ids,
                "test": test_index

            }

        print("fold_num:", fold_num)

        print("train data")
        print("n=", len(tr_ids))

        print("validation data")
        print("n=", len(val_ids))

        print("test data")
        print("n=", len(test_index))

        print()

        fold_num += 1

        print("-" * 25)

    return data_partitions


def validate_partitions(
    data_partitions,
    sample_ids,
    valid_set_portion=0.1,
    test_set_portion=0.2
):

    if not isinstance(sample_ids, set):

        sample_ids = set(sample_ids)

    num_pts = len(sample_ids)

    print("total number of ids:", num_pts)

    tr_set_accum = set([])
    val_set_accum = set([])
    test_set_accum = set([])
    all_accum = set([])

    for fold_num in data_partitions:

        print("fold_num", fold_num)

        tr_ids = data_partitions[fold_num]["train"]
        val_ids = data_partitions[fold_num]["validation"]
        te_ids = data_partitions[fold_num]["test"]

        tr_val = set(tr_ids).intersection(val_ids)

        tr_te = set(tr_ids).intersection(te_ids)

        te_val = set(te_ids).intersection(val_ids)

        tr_size = len(tr_ids) + len(val_ids)

        for s in (
            tr_val,
            tr_te,
            te_val
        ):

            assert len(s) == 0

        s_union = (
            set(tr_ids)
            .union(val_ids)
            .union(te_ids)
        )

        assert len(s_union) == num_pts

        tr_set_accum = (
            tr_set_accum.union(tr_ids)
        )

        val_set_accum = (
            val_set_accum.union(val_ids)
        )

        test_set_accum = (
            test_set_accum.union(te_ids)
        )

        all_accum = (
            all_accum
            .union(tr_set_accum)
            .union(val_set_accum)
            .union(test_set_accum)
        )

    print(
        "total accum train ids:",
        len(tr_set_accum)
    )

    print(
        "total accum val ids:",
        len(val_set_accum)
    )

    print(
        "total accum test ids:",
        len(test_set_accum)
    )

    print(
        "union of all accum: ",
        len(all_accum)
    )

    print(
        "passed intersection and overlap test "
        "(i.e. train, validation and test sets are not",
        "intersecting in each fold)"
    )


def report_label_distrib(labels):

    classes, counts = np.unique(
        labels,
        return_counts=True
    )

    norm_counts = counts / counts.sum()

    for i, label in enumerate(classes):

        print(
            "class:",
            label,
            "norm count:",
            norm_counts[i]
        )


def generate_partition_datatensor(
    pe_datatensor,
    data_partitions
):

    datatensor_partitions = {}

    for run_num in data_partitions:

        datatensor_partitions[run_num] = {}

        for dsettype in data_partitions[run_num]:

            target_ids = (
                data_partitions[run_num][dsettype]
            )

            datatensor_partition = PartitionDataTensor(
                pe_datatensor,
                target_ids,
                dsettype,
                run_num
            )

            datatensor_partitions[
                run_num
            ][
                dsettype
            ] = datatensor_partition

    return datatensor_partitions


# =============================================================
# Construct data loaders
# =============================================================

def construct_load_dataloaders(
    dataset_fold,
    dsettypes,
    config,
    wrk_dir
):
    """
    Construct dataloaders for the dataset for one fold.
    """

    data_loaders = {}
    epoch_loss_avgbatch = {}
    flog_out = {}
    score_dict = {}

    for dsettype in dsettypes:

        if dsettype == "train":

            shuffle = True
            drop_last = True

        else:

            shuffle = False
            drop_last = False

        data_loaders[dsettype] = DataLoader(
            dataset_fold[dsettype],
            batch_size=config["batch_size"],
            shuffle=shuffle,
            num_workers=config["num_workers"],
            drop_last=drop_last
        )

        epoch_loss_avgbatch[dsettype] = []

        score_dict[dsettype] = ContModelScore(
            0,
            0.0,
            0.0
        )

        if wrk_dir:

            flog_out[dsettype] = os.path.join(
                wrk_dir,
                dsettype + ".log"
            )

        else:

            flog_out[dsettype] = None

    return (
        data_loaders,
        epoch_loss_avgbatch,
        score_dict,
        flog_out
    )


# =============================================================
# Concatenate multiple data loaders
# =============================================================

class ConcatDataLoaders:
    """
    Concatenate multiple dataloaders.

    mode:
        cycle:
            Cycle smaller datasets until the largest
            dataset is exhausted.

        common_size:
            Stop when the smallest dataset is exhausted.
    """

    def __init__(
        self,
        dataloaders,
        dataset_names,
        mode="cycle"
    ):

        self.dataloaders = dataloaders
        self.datasetnames = dataset_names
        self.mode = mode

        self.__len__()

    def __iter__(self):

        self.dloader_iterators = []

        for data_loader in self.dataloaders:

            if self.mode == "cycle":

                if len(data_loader) < self.max_num_batches:

                    iterator = cycle(data_loader)

                else:

                    iterator = iter(data_loader)

            elif self.mode == "common_size":

                iterator = iter(data_loader)

            self.dloader_iterators.append(
                iterator
            )

        return self

    def __next__(self):

        batches_lst = []

        for dloader_iter in self.dloader_iterators:

            batch = next(dloader_iter)

            batches_lst.append(batch)

        return tuple(batches_lst)

    def __len__(self):

        lst = sorted([
            len(dloader)
            for dloader in self.dataloaders
        ])

        min_val = lst[0]
        max_val = lst[-1]

        self.min_num_batches = min_val
        self.max_num_batches = max_val

        if self.mode == "cycle":

            return max_val

        elif self.mode == "common_size":

            return min_val


def construct_load_multiple_dataloaders(
    dataset_fold_lst,
    dsettypes,
    config,
    wrk_dir
):
    """
    Construct dataloaders from multiple datasets for one fold.
    """

    data_loaders = {}
    epoch_loss_avgbatch = {}
    flog_out = {}
    score_dict = {}

    print(config)

    loader_mode = config.get("loader_mode")

    datasets_name = config.get("datasets_name")

    print("loader_mode:", loader_mode)
    print("datasets_name:", datasets_name)

    for dsettype in dsettypes:

        if dsettype == "train":

            shuffle = True
            drop_last = True

        else:

            shuffle = False
            drop_last = False

        dloader_lst = []

        for tdict in dataset_fold_lst:

            dloader = DataLoader(
                tdict[dsettype],
                batch_size=config["batch_size"],
                shuffle=shuffle,
                num_workers=config["num_workers"],
                drop_last=drop_last
            )

            dloader_lst.append(dloader)

        data_loaders[dsettype] = ConcatDataLoaders(
            dloader_lst,
            datasets_name,
            mode=loader_mode
        )

        epoch_loss_avgbatch[dsettype] = []

        score_dict[dsettype] = ContModelScore(
            0,
            0.0,
            0.0
        )

        if wrk_dir:

            flog_out[dsettype] = os.path.join(
                wrk_dir,
                dsettype + ".log"
            )

        else:

            flog_out[dsettype] = None

    return (
        data_loaders,
        epoch_loss_avgbatch,
        score_dict,
        flog_out
    )


# =============================================================
# Sample weights
# =============================================================

def compute_weight(y):

    # Weighting samples during loss computation:
    # https://www.sciencedirect.com/science/article/pii/S0092867423003318

    bsize = y.shape[0]

    fill_val = -1.

    r = np.full(
        (bsize, 2),
        fill_val
    )

    num = (
        np.array(y.cpu()) + 1.
    ) ** 6

    denom = np.exp(18.)

    r[:, 0] = 1. + num / denom

    r[:, 1] = np.full(
        (bsize,),
        5.
    )

    return r.min(axis=1)


def compute_weight_23klib(y):

    bsize = y.shape[0]

    fill_val = -1.

    r = np.full(
        (bsize, 2),
        fill_val
    )

    num = (
        np.array(y.cpu()) + 1.
    ) ** 6

    denom = np.exp(13.)

    r[:, 0] = 1. + num / denom

    r[:, 1] = np.full(
        (bsize,),
        5.
    )

    return r.min(axis=1)


def compute_correction_type_weight(
    weight_arr,
    correction_type_mat
):

    return (
        weight_arr * correction_type_mat
    ).sum(axis=1)


# =============================================================
# Outcome columns
# =============================================================

def get_outcome_colnames(
    prefix,
    suffix,
    outcomes=None
):

    if outcomes is None:

        outcomes = [
            "AAedit",
            "NTedit"
        ]

    if suffix:

        return [
            f"{prefix}{col}_{suffix}"
            for col in outcomes
        ]

    else:

        return [
            f"{prefix}{col}"
            for col in outcomes
        ]


# =============================================================
# Validate and clean data partitions
# =============================================================

def run_clean_check_tests(
    df,
    dpartitions,
    prefix,
    suffix,
    outcome
):
    """
    Verify NaN rows for the specified outcomes were removed
    and confirm no overlap between train/validation/test groups.
    """

    outcomes = (
        [outcome]
        if isinstance(outcome, str)
        else list(outcome)
    )

    ocols = get_outcome_colnames(
        prefix,
        suffix,
        outcomes=outcomes
    )

    print(
        "run test to check NaN rows are removed for outcome(s):",
        outcomes
    )

    print(
        ">> True would mean that rows are still there!! <<"
    )

    for run in range(len(dpartitions)):

        print("run:", run)

        for dsettype in [
            "train",
            "validation",
            "test"
        ]:

            indices = (
                dpartitions[run][dsettype]
            )

            print(
                df.loc[
                    indices,
                    ocols
                ].isna().any()
            )

        print()

    print(
        "run test for confirming there is no overlap "
        "between train, validation and test sets"
    )

    print(">> 0 means no overlap <<")

    for run in range(len(dpartitions)):

        print("run:", run)

        tr = df.loc[
            dpartitions[run]["train"],
            "grp_id"
        ]

        va = df.loc[
            dpartitions[run]["validation"],
            "grp_id"
        ]

        te = df.loc[
            dpartitions[run]["test"],
            "grp_id"
        ]

        print(te.isin(tr).sum())
        print(te.isin(va).sum())
        print(va.isin(tr).sum())


def clean_dpartitions(
    dpartitions,
    nan_indices
):
    """
    Remove rows listed in nan_indices from each split
    while preserving order.
    """

    nan_indices = np.asarray(nan_indices)

    dpartitions_upd = {}

    # Support both list-like and dict-like partitions

    run_iter = (
        dpartitions.items()
        if isinstance(dpartitions, dict)
        else enumerate(dpartitions)
    )

    for run, parts in run_iter:

        print("run_id:", run)

        dpartitions_upd[run] = {}

        for dsettype in [
            "train",
            "validation",
            "test"
        ]:

            indices = np.asarray(
                parts[dsettype]
            )

            print(
                f"# of {dsettype} indices:",
                indices.size
            )

            if nan_indices.size:

                mask = ~np.isin(
                    indices,
                    nan_indices
                )

                clean_indices = indices[mask]

            else:

                clean_indices = indices

            print(
                f"# of {dsettype} indices after:",
                clean_indices.size
            )

            dpartitions_upd[run][dsettype] = (
                clean_indices.astype(
                    int,
                    copy=False
                )
            )

        print()

    return dpartitions_upd


# =============================================================
# Plot outcome distributions
# =============================================================

def plot_y_distrib_acrossfolds(
    dpartitions,
    y,
    opt="separate_folds"
):

    if opt == "separate_dsettypes":

        fig, axs = plt.subplots(
            figsize=(9, 11),
            nrows=3,
            constrained_layout=True
        )

        axs = axs.ravel()

        for run_num in range(len(dpartitions)):

            counter = 0

            for dsettype in [
                "train",
                "validation",
                "test"
            ]:

                curr_ax = axs[counter]

                ids = (
                    dpartitions[run_num][dsettype]
                )

                curr_ax.hist(
                    y[ids],
                    alpha=0.3,
                    label=f"{dsettype}_run{run_num}"
                )

                counter += 1

                curr_ax.legend()

    elif opt == "separate_folds":

        fig, axs = plt.subplots(
            figsize=(9, 11),
            nrows=5,
            constrained_layout=True
        )

        axs = axs.ravel()

        for run_num in range(len(dpartitions)):

            curr_ax = axs[run_num]

            for dsettype in [
                "train",
                "validation",
                "test"
            ]:

                ids = (
                    dpartitions[run_num][dsettype]
                )

                curr_ax.hist(
                    y[ids],
                    alpha=0.4,
                    label=f"{dsettype}_run{run_num}"
                )

                curr_ax.legend()


# =============================================================
# Training data wrapper
# =============================================================

class TrainingDataWrapper:
    """Prepare model-ready datasets with explicit normalization provenance.

    stage='pretraining', scaler_mode='fit': fit on the input training dataset.
    stage='finetuning', scaler_mode='reuse': reuse the pretrained scaler (A).
    stage='finetuning', scaler_mode='fit': fit a new fine-tuning scaler (B).
    stage='testing', scaler_mode='reuse': use the deployed model's scaler.

    Supply normalizer_info_path (recommended, checks metadata) OR normalizer_dict
    for reuse. normalize_opt selects standardize, minmax, or max for CodonPrime;
    None defaults to standardize for fit and infers the saved type for reuse.
    Omitting stage keeps the legacy fit/reuse behavior inferred from the scaler.
    Training stages retain the existing shared-input scaler and 5-fold split;
    fit is NOT fold-specific. Testing returns an unpartitioned tensor, no folds,
    and permits outcome=None for unlabeled data. Keep separate depo_name values.
    PRIDICT retains its original fixed-scale training behavior.
    """

    def __init__(
        self,
        df,
        model_name,
        outcome_prefix=None,
        outcome_suffix=None,
        outcome=None,
        wsize=40,
        tfolder="MK_data",
        repo_dir=".",
        include_MFE=True,
        include_addendumfeat=True,
        feature_list=None,
        depo_name=None,
        extra_seqfeat_cols=None,
        stage=None,
        scaler_mode=None,
        normalize_opt=None,
        normalizer_dict=None,
        normalizer_info_path=None,
        **kwargs
    ):

        self.df = df

        self.model_name = model_name

        self.outcome_prefix = outcome_prefix
        self.outcome_suffix = outcome_suffix
        self.outcome = outcome

        self.wsize = wsize

        self.tfolder = tfolder
        self.repo_dir = repo_dir

        self.include_MFE = include_MFE
        self.include_addendumfeat = include_addendumfeat

        self.feature_list = feature_list

        self.depo_name = depo_name

        self.extra_seqfeat_cols = (
            extra_seqfeat_cols or []
        )

        # Configure normalization before creating files or processing sequences.
        self.stage = "legacy" if stage is None else stage
        if self.stage not in {"legacy", "pretraining", "finetuning", "testing"}:
            raise ValueError("stage must be 'pretraining', 'finetuning', or 'testing'.")
        if normalizer_dict is not None and normalizer_info_path is not None:
            raise ValueError("Supply normalizer_dict OR normalizer_info_path, not both.")
        supplied = normalizer_dict is not None or normalizer_info_path is not None
        if scaler_mode is None:
            if self.stage == "pretraining":
                scaler_mode = "fit"
            elif self.stage in {"finetuning", "testing"}:
                scaler_mode = "reuse"
            else:
                scaler_mode = "reuse" if supplied else "fit"
        if scaler_mode not in {"fit", "reuse"}:
            raise ValueError("scaler_mode must be 'fit' or 'reuse'.")
        if self.stage == "pretraining" and scaler_mode != "fit":
            raise ValueError("Pretraining requires fit mode; use finetuning to reuse a scaler.")
        if self.stage == "testing" and scaler_mode != "reuse":
            raise ValueError("Testing must reuse the deployed model's fitted scaler.")
        if scaler_mode == "fit" and supplied:
            raise ValueError("Fit mode must not receive an existing scaler.")
        if scaler_mode == "reuse" and not supplied:
            raise ValueError("Reuse mode requires normalizer_info_path or normalizer_dict.")
        if model_name != "CodonPrime" and (scaler_mode == "reuse" or normalize_opt is not None):
            raise ValueError("Configurable fitted scalers are supported for CodonPrime only.")
        if normalize_opt is not None:
            normalize_opt = normalize_opt.lower()
            if normalize_opt not in SeqFeatNormalizer.SCALER_TYPES:
                raise ValueError("normalize_opt must be 'standardize', 'minmax', or 'max'.")
        self.scaler_mode = scaler_mode
        self.normalize_opt = normalize_opt
        self.normalizer_info_path = (os.path.abspath(normalizer_info_path)
                                     if normalizer_info_path is not None else None)
        self.source_normalizer_info = None
        if self.normalizer_info_path is not None:
            info = ReaderWriter.read_data(self.normalizer_info_path)
            self.source_normalizer_info = info
            if info.get("model_name", model_name) != model_name:
                raise ValueError("Normalizer model_name mismatch.")
            if info.get("wsize", wsize) != wsize:
                raise ValueError("Normalizer wsize mismatch.")
            saved_features = info.get("feature_list")
            if saved_features is None:
                saved_norm_cols = info.get("norm_colnames", [])
                saved_features = [c[:-5] for c in saved_norm_cols if c.endswith("_norm")]
            if not saved_features:
                raise ValueError("Saved normalizer is missing its feature schema.")
            if feature_list is not None and list(feature_list) != list(saved_features):
                raise ValueError("feature_list differs from the saved normalizer order.")
            self.feature_list = list(saved_features)
            saved_extras = info.get("extra_seqfeat_cols")
            if saved_extras is not None:
                if extra_seqfeat_cols is not None and list(extra_seqfeat_cols) != list(saved_extras):
                    raise ValueError("extra_seqfeat_cols differs from the saved normalizer order.")
                self.extra_seqfeat_cols = list(saved_extras)
            normalizer_dict = info["normalizer_dict"]
            if info.get("normalize_opt") is not None:
                if self.normalize_opt is not None and self.normalize_opt != info["normalize_opt"]:
                    raise ValueError("normalize_opt differs from saved normalizer metadata.")
                self.normalize_opt = info["normalize_opt"]
        if self.scaler_mode == "reuse" and not normalizer_dict:
            raise ValueError("Saved normalizer_dict is empty; refusing to fit.")
        self.normalizer_dict = deepcopy(normalizer_dict)
        self.normalizer_source = (self.normalizer_info_path or "provided normalizer_dict"
                                  if self.scaler_mode == "reuse" else self.tfolder)

        # Create dataset directory

        self.tdir = create_directory(
            os.path.join(
                repo_dir,
                "dataset",
                tfolder
            )
        )

        # Create output directory

        self.dump_dir = create_directory(
            os.path.join(
                self.tdir,
                f"dtensorpartition_{model_name}_{self.depo_name}"
            )
        )

        if self.normalizer_info_path is not None:
            destination = os.path.join(
                self.dump_dir, f"normalizer_info_{self.outcome_suffix}_wsize{self.wsize}.pkl"
            )
            if os.path.realpath(destination) == os.path.realpath(self.normalizer_info_path):
                raise ValueError("Choose a separate depo_name to avoid overwriting the source scaler.")

        # CV stages use the existing NaN-index files; external testing does not split.
        self.nan_indices = None
        if self.stage != "testing":
            if outcome_suffix is None:
                raise ValueError("outcome_suffix is required for training datasets.")
            nan_index_path = os.path.join(
                self.tdir, f"{outcome_suffix.lower()}_indices_nan.pkl"
            )
            if not os.path.exists(nan_index_path):
                raise FileNotFoundError(f"NaN index file not found: {nan_index_path}")
            self.nan_indices = ReaderWriter.read_data(nan_index_path)

    def process_df(
        self,
        df,
        normalizer_fn=MinMaxNormalizer
    ):

        print("--- processing input data frame ---")

        df = df.copy().reset_index(drop=True)

        pe_seq_processor = PESeqProcessor()

        # -----------------------------------------------------
        # Correction type one-hot encoding
        # -----------------------------------------------------

        if "correction_type_categ" not in df.columns:

            print(
                "--- creating correction type categories ---"
            )

            correction_categs = [
                "Deletion",
                "Insertion",
                "Replacement"
            ]

            df["correction_type_categ"] = pd.Categorical(
                df["Correction_Type"],
                categories=correction_categs
            )

            correction_type_df = pd.get_dummies(
                df["correction_type_categ"],
                prefix="Correction",
                prefix_sep="_"
            )

            df = pd.concat(
                [
                    df,
                    correction_type_df
                ],
                axis=1
            )

        correction_cols = [
            "Correction_Deletion",
            "Correction_Insertion",
            "Correction_Replacement"
        ]

        for col in correction_cols:

            if col in df.columns:

                df[col] = df[col].astype(int)

        # -----------------------------------------------------
        # Sequence ID
        # -----------------------------------------------------

        if "seq_id" not in df.columns:

            print("--- creating seq_id ---")

            df["seq_id"] = [
                f"seq_{i}"
                for i in range(df.shape[0])
            ]

        # -----------------------------------------------------
        # Sequence alignment
        # -----------------------------------------------------

        (
            tdf,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols
        ) = pe_seq_processor.process_init_mut_seqs(
            df,
            "wide_initial_target",
            "wide_mutated_target",
            align_symbol=2
        )

        df = pd.merge(
            df,
            tdf[
                [
                    "seq_id",
                    "wide_initial_target_align",
                    "wide_mutated_target_align"
                ]
            ],
            how="inner",
            on="seq_id"
        )

        check_na(proc_seq_init_df)
        check_na(proc_seq_mut_df)
        check_na(tdf)

        # -----------------------------------------------------
        # Feature normalization
        # -----------------------------------------------------

        if normalizer_fn == MinMaxNormalizer:

            normalizer = MinMaxNormalizer(
                include_MFE=self.include_MFE,
                include_addendumfeat=self.include_addendumfeat
            )

            norm_colnames = (
                normalizer.normalize_cont_cols_max(
                    df,
                    suffix="_norm"
                )
            )

            normalizer_dict = getattr(
                normalizer,
                "normalizer_dict",
                {}
            )

        elif normalizer_fn == SeqFeatNormalizer:

            normalizer = SeqFeatNormalizer(
                feature_list=self.feature_list,
                normalizer_dict=self.normalizer_dict,
                scaler_mode=self.scaler_mode
            )
            norm_colnames = normalizer.normalize_cont_cols(
                df, normalize_opt=self.normalize_opt, suffix="_norm"
            )
            normalizer_dict = normalizer.normalizer_dict
            self.normalize_opt = normalizer.normalize_opt
            # Record the actual ordered features even for a default feature list.
            self.feature_list = [col[:-5] for col in norm_colnames]

        else:

            raise ValueError(
                f"Unsupported normalizer function: "
                f"{normalizer_fn}"
            )

        return (
            norm_colnames,
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            normalizer_dict
        )

    def get_final_seqfeat_colnames(
        self,
        norm_colnames,
        df
    ):
        """
        Build final sequence-level feature columns.

        These include:
        1. Normalized continuous sequence features.
        2. Optional extra non-normalized features.
        """

        final_cols = list(norm_colnames)

        valid_extra_cols = [
            col
            for col in self.extra_seqfeat_cols
            if col in df.columns
            and col not in final_cols
        ]

        missing_extra_cols = [
            col
            for col in self.extra_seqfeat_cols
            if col not in df.columns
        ]

        if missing_extra_cols and self.scaler_mode == "reuse":
            raise ValueError(f"Missing required extra features: {missing_extra_cols}")

        if missing_extra_cols:

            print(
                "Warning: extra seq-level feature "
                "columns not found:",
                missing_extra_cols
            )

        for col in valid_extra_cols:

            if df[col].dtype == bool:

                df[col] = df[col].astype(int)

        final_cols += valid_extra_cols

        print(
            "Number of normalized seq-level features:",
            len(norm_colnames)
        )

        print(
            "Extra seq-level features added:",
            valid_extra_cols
        )

        print(
            "Total seq-level features:",
            len(final_cols)
        )

        return final_cols

    def run(self):
        """
        Main pipeline for wrapping training data.
        """

        print(
            f"--- running TrainingDataWrapper "
            f"for model: {self.model_name} ---"
        )

        print(f"Stage: {self.stage} | scaler_mode: {self.scaler_mode}")
        print(f"Normalizer source: {self.normalizer_source}")

        # -----------------------------------------------------
        # Select normalizer
        # -----------------------------------------------------

        if self.model_name == "CodonPrime":

            normalizer_fn = SeqFeatNormalizer

        elif self.model_name == "Pridict":

            normalizer_fn = MinMaxNormalizer

        else:

            raise ValueError(
                f"Unsupported model name: {self.model_name}"
            )

        # -----------------------------------------------------
        # Step 1: Process dataframe
        # -----------------------------------------------------

        (
            norm_colnames,
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            normalizer_dict
        ) = self.process_df(
            self.df,
            normalizer_fn=normalizer_fn
        )

        # -----------------------------------------------------
        # Step 1.5: Final sequence-level feature columns
        # -----------------------------------------------------

        seqfeat_colnames = (
            self.get_final_seqfeat_colnames(
                norm_colnames,
                df
            )
        )

        # -----------------------------------------------------
        # Step 2: Outcome columns
        # -----------------------------------------------------

        if self.stage == "testing" and self.outcome is None:
            y_ref = []
        else:
            outcomes = [self.outcome] if isinstance(self.outcome, str) else self.outcome
            y_ref = get_outcome_colnames(
                self.outcome_prefix or "", self.outcome_suffix, outcomes
            )
            missing = [col for col in y_ref if col not in df.columns]
            if missing:
                raise ValueError(f"Missing requested outcome columns: {missing}")

        # -----------------------------------------------------
        # Step 3: Create datatensor
        # -----------------------------------------------------

        dtensor = create_datatensor(
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            seqfeat_colnames,
            window=self.wsize,
            y_ref=y_ref
        )

        if self.source_normalizer_info is not None:
            saved_cols = self.source_normalizer_info.get("seqlevel_feat_colnames")
            if saved_cols is not None and list(saved_cols) != list(dtensor.seqlevel_feat_colnames):
                raise ValueError("Final tensor feature order differs from the saved model schema.")
        if self.stage == "testing":
            dpartitions_upd = None
            print("--- External testing: no cross-validation partitioning ---")
        else:
            # -----------------------------------------------------
            # Step 4: Create partitions
            # -----------------------------------------------------

            dpartitions = get_stratified_partitions(
                df["grp_id"].values,
                num_folds=5,
                valid_set_portion=0.2,
                random_state=42
            )

            # -----------------------------------------------------
            # Step 5: Validate partitions
            # -----------------------------------------------------

            validate_partitions(
                dpartitions,
                sample_ids=range(
                    df["grp_id"].shape[0]
                ),
                valid_set_portion=0.2,
                test_set_portion=0.2
            )

            # -----------------------------------------------------
            # Step 6: Remove rows with NaNs
            # -----------------------------------------------------

            dpartitions_upd = clean_dpartitions(
                dpartitions,
                self.nan_indices
            )

            # -----------------------------------------------------
            # Step 7: Final checks
            # -----------------------------------------------------

            run_clean_check_tests(
                df,
                dpartitions_upd,
                self.outcome_prefix,
                suffix=self.outcome_suffix,
                outcome=self.outcome
            )

            # -----------------------------------------------------
            # Step 8: Plot Y distribution
            # -----------------------------------------------------

            plot_y_distrib_acrossfolds(
                dpartitions_upd,
                dtensor.y_score.numpy(),
                opt="separate_folds"
            )

        # -----------------------------------------------------
        # Save fitted/reused normalizer after successful data preparation
        # -----------------------------------------------------

        normalizer_info = {

            "normalizer_dict":
                normalizer_dict,

            "norm_colnames":
                norm_colnames,

            "feature_list":
                self.feature_list,

            "extra_seqfeat_cols":
                self.extra_seqfeat_cols,

            "model_name":
                self.model_name,

            "outcome_suffix":
                self.outcome_suffix,

            "wsize": self.wsize,
            "stage": self.stage,
            "scaler_mode": self.scaler_mode,
            "normalize_opt": self.normalize_opt,
            "normalizer_source": self.normalizer_source,
            "normalizer_fit_scope": (
                self.source_normalizer_info.get("normalizer_fit_scope", "unknown")
                if self.source_normalizer_info is not None
                else ("input_dataframe" if self.scaler_mode == "fit" and self.model_name == "CodonPrime" else "unknown")
            ),
            "seqlevel_feat_colnames": list(dtensor.seqlevel_feat_colnames)
        }

        normalizer_info_path = os.path.join(
            self.dump_dir,
            f"normalizer_info_{self.outcome_suffix}_"
            f"wsize{self.wsize}.pkl"
        )

        ReaderWriter.dump_data(
            normalizer_info,
            normalizer_info_path
        )

        print("Saved normalizer info to:")

        print(normalizer_info_path)

        # Optional backward-compatible save

        normalizer_dict_path = os.path.join(
            self.dump_dir,
            f"normalizer_dict_{self.outcome_suffix}_"
            f"wsize{self.wsize}.pkl"
        )

        ReaderWriter.dump_data(
            normalizer_dict,
            normalizer_dict_path
        )

        print("Saved normalizer_dict to:")

        print(normalizer_dict_path)

        # -----------------------------------------------------
        # Step 9: Save outputs
        # -----------------------------------------------------

        dpartition_path = os.path.join(
            self.dump_dir,
            f"dpartitions_{self.outcome_suffix}_"
            f"wsize{self.wsize}.pkl"
        )

        dtensor_path = os.path.join(
            self.dump_dir,
            f"dtensor_{self.outcome_suffix}_"
            f"wsize{self.wsize}.pkl"
        )

        if dpartitions_upd is not None:
            ReaderWriter.dump_data(dpartitions_upd, dpartition_path)
            print("Saved dpartitions to:", dpartition_path)

        ReaderWriter.dump_data(
            dtensor,
            dtensor_path
        )

        print("Saved dtensor to:")

        print(dtensor_path)

        return (
            seqfeat_colnames,
            dtensor,
            dpartitions_upd,
            normalizer_dict
        )
