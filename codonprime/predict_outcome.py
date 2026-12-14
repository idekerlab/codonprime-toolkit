"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

CodonPrime model inference and data preparation.

This module provides the end-to-end framework for running CodonPrime model
inference — from feature extraction and sequence preprocessing to dataloader
construction and prediction. It wraps model retrieval, configuration loading,
and inference logic for both single-sequence and batch pegRNA prediction.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data_preprocess import PESeqProcessor, SeqInfoExtractor, SeqFeatExtractor
from .hyperparam import get_saved_config
from .dataset import create_datatensor, SeqFeatNormalizer
from .model import MaskGenerator
from .utilities import *
from .run_workflow import build_codonPrime_model

# XZ0: 26 continuous features in the exact training order.
XZfeat0 = [
    "Correction_Length", "Correction_Length_effective",
    "RToverhanglength", "RTlength", "PBSlength", "RToverhangmatches",
    "MFE_1", "MFE_2", "MFE_3", "MFE_4", "MFE_8", "MFE_9", "MFE_10",
    "Tm_PBS", "Tm_RTT", "Tm_ext",
    "nGC_PBS", "nGC_RTT", "nGC_ext", "nGC_RToverhang",
    "fGC_PBS", "fGC_RTT", "fGC_ext", "fGC_RToverhang",
    "DeepSpCas9_score", "deepeditposition",
]

extra_seqfeat_cols = [
    "Correction_Deletion",
    "Correction_Insertion",
    "Correction_Replacement",
    "PAM",
]

# These two columns are appended by create_datatensor.
NAN_FLAG_COLS = ["original_base_mt_nan", "edited_base_mt_nan"]


class CodonPrimeModel:
    def __init__(
        self,
        device,
        wsize=40,
        fdtype=torch.float32,
        seqfeat_only=False,
        model_name="CodonPrime",
        seqinfo_extractor=None,
        seqfeat_extractor=None,
        normalizer_dict=None,
        seqfeat_list=None,
        extra_seqfeat_cols=None,
    ):
        self.device = device
        self.wsize = wsize
        self.fdtype = fdtype
        self.seqfeat_only = seqfeat_only
        self.model_name = model_name

        self.seqinfo_extractor = seqinfo_extractor
        self.seqfeat_extractor = seqfeat_extractor

        # Training scalers are stored here
        self.normalizer_dict = normalizer_dict or {}

        self.seqfeat_list = list(XZfeat0 if seqfeat_list is None else seqfeat_list)
        self.extra_seqfeat_cols = list(
            globals()["extra_seqfeat_cols"]
            if extra_seqfeat_cols is None else extra_seqfeat_cols
        )
        self.expected_seqfeat_colnames = (
            [c + "_norm" for c in self.seqfeat_list]
            + self.extra_seqfeat_cols + NAN_FLAG_COLS
        )
        if len(set(self.expected_seqfeat_colnames)) != len(self.expected_seqfeat_colnames):
            raise ValueError("Duplicate sequence-level feature names.")

        self.models = None
        self.models_dict = None
        self.z_dim = None
        self.options = None

    # ======================================================
    # Model loading
    # ======================================================

    def _load_model_config(self, mconfig_dir):
        mconfig, options = get_saved_config(mconfig_dir)
        return mconfig, options

    def _build_base_model(self, mconfig, options):
        model_config = mconfig["model_config"]

        models, z_dim = build_codonPrime_model(
            model_config=model_config,
            options=options,
            fdtype=self.fdtype,
            device=self.device,
        )

        return models, z_dim

    def _load_model_statedict_(self, models, model_dir):
        state_dict_dir = os.path.join(model_dir, "model_statedict")

        for m, m_name in models:
            state_path = os.path.join(state_dict_dir, f"{m_name}.pkl")
            state_dict = torch.load(state_path, map_location=self.device)
            m.load_state_dict(state_dict)

        for m, _ in models:
            m.type(self.fdtype).to(self.device)
            m.eval()

        return models

    def build_retrieve_models(self, model_dir):
        mconfig_dir = os.path.join(model_dir, "config")

        mconfig, options = self._load_model_config(mconfig_dir)
        models, z_dim = self._build_base_model(mconfig, options)
        models = self._load_model_statedict_(models, model_dir)

        self.models = models
        self.models_dict = {name: m for m, name in models}
        self.z_dim = z_dim
        self.options = options

        return models, z_dim, options

    # ======================================================
    # Feature preparation
    # ======================================================

    def _standardize_correction_type(self, df):
        edit_type_map = {
            "del": "Deletion",
            "deletion": "Deletion",
            "Deletion": "Deletion",

            "ins": "Insertion",
            "insertion": "Insertion",
            "Insertion": "Insertion",

            "sub": "Replacement",
            "replace": "Replacement",
            "replacement": "Replacement",
            "Replacement": "Replacement",
        }

        if "Correction_Type" not in df.columns:
            if "edit_type" not in df.columns:
                raise ValueError("Need either Correction_Type or edit_type column.")

            df["Correction_Type"] = df["edit_type"].astype(str).map(edit_type_map)

        if df["Correction_Type"].isna().any():
            bad_vals = (
                df.loc[df["Correction_Type"].isna(), "edit_type"]
                .unique()
                .tolist()
            )
            raise ValueError(f"Unknown edit_type values detected: {bad_vals}")

        return df

    def _build_feature_df_from_raw(self, raw_df):
        from time import perf_counter

        total_start = perf_counter()
        df = raw_df.copy().reset_index(drop=True)
        print(f"[FEATURE TIMING] Starting feature extraction for {len(df):,} rows", flush=True)

        def timed_step(name, func, frame):
            print(f"[FEATURE TIMING] {name}: starting", flush=True)
            start = perf_counter()
            result = func(frame)
            elapsed = perf_counter() - start
            print(f"[FEATURE TIMING] {name}: {elapsed:.3f} s", flush=True)
            return result

        if self.seqinfo_extractor is None:
            raise ValueError("seqinfo_extractor is None.")

        if hasattr(self.seqinfo_extractor, "extract_seqinfo"):
            df = timed_step("extract_seqinfo", self.seqinfo_extractor.extract_seqinfo, df)
        elif hasattr(self.seqinfo_extractor, "run"):
            df = timed_step("seqinfo.run", self.seqinfo_extractor.run, df)
        else:
            raise ValueError(
                "seqinfo_extractor must have .extract_seqinfo(df) or .run(df)."
            )

        if self.seqfeat_extractor is None:
            raise ValueError("seqfeat_extractor is None.")

        for name in (
            "add_lengths",
            "add_poly_features",
            "add_gc_features",
            "add_tm_features",
            "add_spcas9_score",
            "add_pam_feature",
            "add_mfe_features",
            "add_RToverhang_feature",
            "add_Tm_Wallace",
        ):
            df = timed_step(name, getattr(self.seqfeat_extractor, name), df)

        df = timed_step("standardize_correction_type", self._standardize_correction_type, df)

        print(f"[FEATURE TIMING] Total feature extraction: {perf_counter() - total_start:.3f} s", flush=True)
        return df

    def _add_correction_onehot(self, df):
        # Encode correction type only; do not replace real PAM values.
        correction_categs = ["Deletion", "Insertion", "Replacement"]
        if not df["Correction_Type"].isin(correction_categs).all():
            raise ValueError("Invalid Correction_Type values.")
        df["correction_type_categ"] = pd.Categorical(
            df["Correction_Type"], categories=correction_categs
        )
        for category in correction_categs:
            df[f"Correction_{category}"] = df["Correction_Type"].eq(category).astype(int)
        return df

    def _normalize_features(self, df):
        # Inference must reuse the fitted training scaler, never fit on test data.
        feature_list = self.seqfeat_list
        scaler_key = "_".join(feature_list)
        scaler = self.normalizer_dict.get(scaler_key)
        if scaler is None or not hasattr(scaler, "transform"):
            raise ValueError("Missing fitted scaler for the exact ordered feature list.")
        if getattr(scaler, "n_features_in_", None) != len(feature_list):
            raise ValueError("Scaler feature dimension mismatch.")
        if hasattr(scaler, "feature_names_in_") and list(scaler.feature_names_in_) != feature_list:
            raise ValueError("Scaler feature order mismatch.")
        if not np.isfinite(df[feature_list].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite raw features.")
        values = scaler.transform(df[feature_list])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite normalized features.")
        norm_colnames = [c + "_norm" for c in feature_list]
        df[norm_colnames] = values
        return norm_colnames

    def _process_df(self, df):
        df = df.copy().reset_index(drop=True)

        if "seq_id" not in df.columns:
            df["seq_id"] = [f"seq_{i}" for i in range(df.shape[0])]

        df = self._standardize_correction_type(df)
        df = self._add_correction_onehot(df)

        pe_seq_processor = PESeqProcessor()

        (
            tdf,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
        ) = pe_seq_processor.process_init_mut_seqs(
            df,
            "wide_initial_target",
            "wide_mutated_target",
            align_symbol=2,
        )

        df = pd.merge(
            df,
            tdf[
                [
                    "seq_id",
                    "wide_initial_target_align",
                    "wide_mutated_target_align",
                    "Correction_Length_effective",
                ]
            ],
            how="inner",
            on="seq_id",
            suffixes=("", "_alignproc"),
        )

        if "Correction_Length_effective_alignproc" in df.columns:
            df["Correction_Length_effective"] = df[
                "Correction_Length_effective_alignproc"
            ]
            df = df.drop(columns=["Correction_Length_effective_alignproc"])

        check_na(proc_seq_init_df)
        check_na(proc_seq_mut_df)
        check_na(tdf)

        missing_seqfeat = [c for c in self.seqfeat_list if c not in df.columns]
        if missing_seqfeat:
            raise ValueError(
                f"Missing seqfeat_list columns before normalization: {missing_seqfeat}"
            )

        missing_extra = [c for c in self.extra_seqfeat_cols if c not in df.columns]
        if missing_extra:
            raise ValueError(f"Missing extra_seqfeat_cols: {missing_extra}")

        norm_colnames = self._normalize_features(df)

        seqfeat_colnames = list(norm_colnames)

        for col in self.extra_seqfeat_cols:
            if col in df.columns and col not in seqfeat_colnames:
                seqfeat_colnames.append(col)

        return (
            seqfeat_colnames,
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
        )

    def _construct_datatensor(
        self,
        seqfeat_colnames,
        df,
        proc_seq_init_df,
        num_init_cols,
        proc_seq_mut_df,
        num_mut_cols,
        y_ref=None,
    ):
        if y_ref is None:
            y_ref = []

        dtensor = create_datatensor(
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            seqfeat_colnames,
            window=self.wsize,
            y_ref=y_ref,
        )

        if list(dtensor.seqlevel_feat_colnames) != self.expected_seqfeat_colnames:
            raise ValueError("Actual tensor feature names/order do not match the model schema.")
        if dtensor.seqlevel_feat.shape[1] != len(self.expected_seqfeat_colnames):
            raise ValueError("Actual tensor feature dimension mismatch.")
        if not torch.isfinite(dtensor.seqlevel_feat).all():
            raise ValueError("Nonfinite sequence-level tensor features.")
        return dtensor

    def _construct_dloader(self, dtensor, batch_size):
        return DataLoader(
            dtensor,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            sampler=None,
        )

    # ======================================================
    # Public data preparation
    # ======================================================

    def prepare_data(
        self,
        df,
        y_ref=None,
        batch_size=500,
        return_processed_df=False,
    ):
        if y_ref is None:
            y_ref = []

        (
            seqfeat_colnames,
            df_proc,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
        ) = self._process_df(df)

        dtensor = self._construct_datatensor(
            seqfeat_colnames,
            df_proc,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            y_ref=y_ref,
        )

        dloader = self._construct_dloader(dtensor, batch_size)

        if return_processed_df:
            return dloader, df_proc, list(dtensor.seqlevel_feat_colnames)

        return dloader

    def prepare_data_from_raw(
        self,
        raw_df,
        y_ref=None,
        batch_size=500,
        return_processed_df=False,
    ):
        feature_df = self._build_feature_df_from_raw(raw_df)

        return self.prepare_data(
            feature_df,
            y_ref=y_ref,
            batch_size=batch_size,
            return_processed_df=return_processed_df,
        )

    # ======================================================
    # Prediction
    # ======================================================

    def _run_prediction(self, dloader, y_ref=None):

        assert self.models_dict is not None, \
            "Call build_retrieve_models(model_dir) first."

        assert self.options is not None, \
            "Model options are not loaded."

        device = self.device
        fdtype = self.fdtype
        models_dict = self.models_dict
        options = self.options

        mask_gen = MaskGenerator()

        log1ptransform = options.get("log1ptransform", False)

        target_names = options.get(
            "target_names",
            ["AAedit", "NTedit"]
        )

        target_outcome = options.get(
            "target_outcome",
            "NTedit"
        )

        # --------------------------------------------------
        # IMPORTANT FIX
        # --------------------------------------------------

        seqfeat_only = (
            self.seqfeat_only
            or options.get("seqfeat_only", False)
        )

        use_seqfeat = options.get(
            "use_seqfeat",
            True
        )

        if seqfeat_only:
            use_seqfeat = True

        print(f"[PREDICT CHECK] seqfeat_only = {seqfeat_only}")
        print(f"[PREDICT CHECK] use_seqfeat = {use_seqfeat}")

        # --------------------------------------------------

        if target_outcome in target_names:
            outcome_indx = target_names.index(target_outcome)
        else:
            outcome_indx = 0

        all_pred = []
        all_true = []
        all_ids = []
        has_true = False

        with torch.no_grad():

            for samples_batch in dloader:

                if len(samples_batch) == 13:

                    (
                        X_init_nucl,
                        X_init_proto,
                        X_init_pbs,
                        X_init_rt,
                        X_mut_nucl,
                        X_mut_pbs,
                        X_mut_rt,
                        x_init_len,
                        x_mut_len,
                        seqlevel_feat,
                        y_val,
                        _dummy_idx,
                        b_seqs_id,
                    ) = samples_batch

                    has_y = True

                elif len(samples_batch) == 11:

                    (
                        X_init_nucl,
                        X_init_proto,
                        X_init_pbs,
                        X_init_rt,
                        X_mut_nucl,
                        X_mut_pbs,
                        X_mut_rt,
                        x_init_len,
                        x_mut_len,
                        seqlevel_feat,
                        b_seqs_id,
                    ) = samples_batch

                    y_val = None
                    has_y = False

                else:

                    raise ValueError(
                        f"Unexpected batch length {len(samples_batch)}"
                    )

                seqlevel_feat = (
                    seqlevel_feat
                    .type(fdtype)
                    .to(device)
                )

                # ==================================================
                # SEQFEAT ONLY
                # ==================================================

                if seqfeat_only:

                    seq_feat_emb = models_dict[
                        "seqlevel_featembeder"
                    ](seqlevel_feat)

                    model_input = seq_feat_emb

                # ==================================================
                # FULL MODEL
                # ==================================================

                else:

                    X_init_batch = models_dict[
                        "init_annot_embed"
                    ](
                        X_init_nucl.to(device),
                        X_init_proto.to(device),
                        X_init_pbs.to(device),
                        X_init_rt.to(device),
                    )

                    X_mut_batch = models_dict[
                        "mut_annot_embed"
                    ](
                        X_mut_nucl.to(device),
                        X_mut_pbs.to(device),
                        X_mut_rt.to(device),
                    )

                    x_init_m = mask_gen.create_content_mask(
                        (
                            X_init_batch.shape[0],
                            X_init_batch.shape[1]
                        ),
                        x_init_len,
                    ).to(device)

                    x_mut_m = mask_gen.create_content_mask(
                        (
                            X_mut_batch.shape[0],
                            X_mut_batch.shape[1]
                        ),
                        x_mut_len,
                    ).to(device)

                    _, z_init = models_dict[
                        "init_encoder"
                    ].forward_complete(
                        X_init_batch,
                        x_init_len,
                        requires_grad=False,
                    )

                    _, z_mut = models_dict[
                        "mut_encoder"
                    ].forward_complete(
                        X_mut_batch,
                        x_mut_len,
                        requires_grad=False,
                    )

                    init_mask = x_init_m[:, : z_init.shape[1]]
                    mut_mask = x_mut_m[:, : z_mut.shape[1]]

                    # RTT annotations are not binary attention masks.
                    rt_init_annot = X_init_rt[:, :z_init.shape[1]].to(device)
                    rt_mut_annot = X_mut_rt[:, :z_mut.shape[1]].to(device)
                    rt_init_mask = (
                        ((rt_init_annot == 1) | (rt_init_annot == 2))
                        & init_mask.bool()
                    )
                    rt_mut_mask = (
                        ((rt_mut_annot == 1) | (rt_mut_annot == 2))
                        & mut_mask.bool()
                    )

                    s_init_global, _ = models_dict[
                        "global_featemb_init_attn"
                    ](
                        z_init,
                        mask=init_mask,
                    )

                    s_init_local, _ = models_dict[
                        "local_featemb_init_attn"
                    ](
                        z_init,
                        mask=rt_init_mask,
                    )

                    s_mut_global, _ = models_dict[
                        "global_featemb_mut_attn"
                    ](
                        z_mut,
                        mask=mut_mask,
                    )

                    s_mut_local, _ = models_dict[
                        "local_featemb_mut_attn"
                    ](
                        z_mut,
                        mask=rt_mut_mask,
                    )

                    model_input = torch.cat(
                        [
                            s_init_global,
                            s_init_local,
                            s_mut_global,
                            s_mut_local,
                        ],
                        dim=-1,
                    )

                    if use_seqfeat:

                        seq_feat_emb = models_dict[
                            "seqlevel_featembeder"
                        ](seqlevel_feat)

                        model_input = torch.cat(
                            [
                                model_input,
                                seq_feat_emb
                            ],
                            dim=-1,
                        )

                y_hat_logit = models_dict[
                    "decoder"
                ](model_input)

                if y_hat_logit.ndim == 1:
                    y_hat_logit = y_hat_logit.unsqueeze(-1)

                if y_hat_logit.shape[1] > 1:
                    y_hat_logit = y_hat_logit[:, outcome_indx]
                else:
                    y_hat_logit = y_hat_logit.squeeze(-1)

                if log1ptransform:
                    y_pred = torch.expm1(y_hat_logit)
                else:
                    y_pred = y_hat_logit

                all_pred.extend(
                    y_pred.detach().cpu().tolist()
                )

                all_ids.extend(
                    list(b_seqs_id)
                )

                if has_y:

                    y_val = y_val.type(fdtype).to(device)

                    if (
                        y_val.ndim > 1
                        and y_val.shape[1] > 1
                    ):
                        y_true = y_val[:, outcome_indx]
                    else:
                        y_true = y_val.squeeze(-1)

                    all_true.extend(
                        y_true.detach().cpu().tolist()
                    )

                    has_true = True

        if y_ref is None:
            y_ref = [target_outcome]

        if has_true:

            pred_df = build_predictions_df(
                all_ids,
                all_true,
                all_pred,
                y_ref_names=y_ref,
            )

        else:

            pred_df = build_predictions_df(
                all_ids,
                None,
                all_pred,
                y_ref_names=y_ref,
            )

        return pred_df

    def predict_from_dloader(self, dloader, model_dir, y_ref=None):
        self.build_retrieve_models(model_dir)
        return self._run_prediction(dloader, y_ref=y_ref)

    def predict_from_raw_df(
        self,
        raw_df,
        model_dir,
        y_ref=None,
        batch_size=500,
        return_processed_df=False,
    ):
        result = self.prepare_data_from_raw(
            raw_df,
            y_ref=[],
            batch_size=batch_size,
            return_processed_df=return_processed_df,
        )

        if return_processed_df:
            dloader, df_proc, seqfeat_colnames = result

            pred_df = self.predict_from_dloader(
                dloader,
                model_dir=model_dir,
                y_ref=y_ref,
            )

            return pred_df, df_proc, seqfeat_colnames

        dloader = result

        pred_df = self.predict_from_dloader(
            dloader,
            model_dir=model_dir,
            y_ref=y_ref,
        )

        return pred_df

    def predict_from_dloader_using_loaded_models(
        self,
        dloader,
        models_dict,
        options=None,
        y_ref=None,
    ):
        self.models_dict = models_dict

        if options is not None:
            self.options = options

        return self._run_prediction(dloader, y_ref=y_ref)

    def predict_ensemble_from_raw_df(
        self, raw_df, model_dirs, target_name="NTedit", batch_size=512
    ):
        """Predict all checkpoints with one shared dataloader and training scaler.

        model_dirs must be in run order and use the same feature schema/scaler.
        Returns the processed dataframe (including measured outcomes, if supplied)
        with per-run predictions, their mean and sample standard deviation.
        """
        raw_df = raw_df.copy().reset_index(drop=True)
        model_dirs = list(model_dirs)
        if raw_df.empty or not model_dirs:
            raise ValueError("Provide input sequences and at least one model directory.")
        if "seq_id" not in raw_df:
            raw_df["seq_id"] = [f"seq_{i}" for i in range(len(raw_df))]
        if raw_df["seq_id"].isna().any() or not raw_df["seq_id"].is_unique:
            raise ValueError("seq_id must be unique and nonmissing.")

        dloader, df_proc, feature_names = self.prepare_data_from_raw(
            raw_df, y_ref=[], batch_size=batch_size, return_processed_df=True
        )
        if not df_proc["seq_id"].is_unique or set(df_proc["seq_id"]) != set(raw_df["seq_id"]):
            raise ValueError("Preprocessing changed the input sequence IDs.")
        out_df = df_proc.set_index("seq_id").loc[raw_df["seq_id"]].reset_index()
        run_cols = []
        for i, model_dir in enumerate(model_dirs):
            print(f"Predicting run_{i}: {model_dir}")
            name = f"{target_name}_run_{i}"
            pred_df = self.predict_from_dloader(dloader, model_dir=model_dir, y_ref=[name])
            if not pred_df["seq_id"].is_unique or set(pred_df["seq_id"]) != set(out_df["seq_id"]):
                raise ValueError(f"Prediction IDs do not match input IDs in run {i}.")
            col = f"pred_{name}"
            out_df[col] = out_df["seq_id"].map(pred_df.set_index("seq_id")[col])
            run_cols.append(col)
        if not np.isfinite(out_df[run_cols].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite predictions.")
        out_df[f"pred_{target_name}_mean"] = out_df[run_cols].mean(axis=1)
        out_df[f"pred_{target_name}_std"] = out_df[run_cols].std(axis=1) if len(run_cols) > 1 else 0.0
        return out_df, feature_names
