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
from torch import nn
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
from tqdm import tqdm

from .data_preprocess import PESeqProcessor, SeqFeatExtractor
from .dataset import create_datatensor, SeqFeatNormalizer, ConcatDataLoaders
from .transformer import Transformer_Net
from .model import AnnotEmbeder_InitSeq, AnnotEmbeder_MutSeq, FeatureEmbAttention, \
                   MLPEmbedder, MLPDecoder, MaskGenerator
from .hyperparam import *
from .utilities import *
from .data_preprocess import Viz_PESeqs, check_editing_alignment_correctness
from .run_workflow import build_codonPrime_model

# ==========================
#  Feature List for CodonPrime – FIXED
# ==========================

seqfeat_xz = [
    # Length-related features
    "Correction_Length", "RToverhanglength", "RTlength", "PBSlength", "extlength",

    # Melting temperature (Tm) features
    "Tm_PBS", "Tm_RTT",

    # Base count / GC content features
    "nGC_PBS", "nGC_RTT", "nGC_ext", "nGC_RHA",
    "fGC_PBS", "fGC_RTT", "fGC_ext", "fGC_RHA",

    # DeepSpCas9 prediction score
    "DeepSpCas9_score",
]


class CodonPrimeModel:
    def __init__(
        self,
        device,
        wsize=40,
        fdtype=torch.float32,
        seqfeat_only=False,
        model_name="CodonPrime",
        seqfeat_extractor=None,     # your setfeat_extractor instance
        scaler_instance=None,
    ):
        """
        Inference wrapper for CodonPrime (single model, HEK only).

        Args
        ----
        device : torch.device
        wsize : int
            Window size used in create_datatensor (must match training).
        fdtype : torch.dtype
        seqfeat_only : bool
            If True, only sequence-level features are used (no sequence encoders).
        model_name : str
        seqfeat_extractor : object or None
            Must provide methods:
              - add_lengths(df)
              - add_poly_features(df)
              - add_gc_features(df)
              - add_tm_features(df)
              - add_spcas9_score(df)
        scaler_instance : str or None
            passed to dataset.SeqFeatNormalizer ; 
            str specifies a pickle file path, None will result in a new scaler instance
        """
        self.device = device
        self.wsize = wsize
        self.fdtype = fdtype
        self.seqfeat_only = seqfeat_only

        self.model_name = model_name
        # ALWAYS use the same feature list as training
        self.seqfeat_list = seqfeat_xz
        self.seqfeat_extractor = seqfeat_extractor

        # set later by build_retrieve_models()
        self.models = None
        self.models_dict = None
        self.z_dim = None
        self.options = None

        self.scaler_instance=scaler_instance

    # ==========================
    #  CONFIG + WEIGHTS
    # ==========================

    def _load_model_config(self, mconfig_dir: str):
        #print("--- loading model config ---")
        mconfig, options = get_saved_config(mconfig_dir)
        return mconfig, options

    def _build_base_model(self, mconfig, options):
        #print("--- building model ---")
        model_config = mconfig["model_config"]
        models, z_dim = build_codonPrime_model(
            model_config=model_config,
            options=options,
            fdtype=self.fdtype,
            device=self.device,
        )
        return models, z_dim

    def _load_model_statedict_(self, models, model_dir: str):
        #print("--- loading trained model ---")
        device = self.device
        fdtype = self.fdtype
        state_dict_dir = os.path.join(model_dir, "model_statedict")

        for m, m_name in models:
            state_path = os.path.join(state_dict_dir, f"{m_name}.pkl")
            state_dict = torch.load(state_path, map_location=device)
            m.load_state_dict(state_dict)

        for m, _ in models:
            m.type(fdtype).to(device)
            m.eval()

        return models


    def build_retrieve_models(self, model_dir: str):
        """
        Load config/options, build architecture, then load weights.

        Sets:
            self.models, self.models_dict, self.z_dim, self.options
        """
        mconfig_dir = os.path.join(model_dir, "config")
        mconfig, options = self._load_model_config(mconfig_dir)

        models, z_dim = self._build_base_model(mconfig, options)
        models = self._load_model_statedict_(models, model_dir)

        self.models = models
        self.models_dict = {name: m for m, name in models}
        self.z_dim = z_dim
        self.options = options

        return models, z_dim, options

    # ==========================
    #  RAW pegRNA DF → FEATURE DF
    # ==========================

    def _build_feature_df_from_raw(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Starting from pegRNA-level input, compute the sequence features
        in seqfeat_xz using seqfeat_extractor.

        Assumes raw_df already has whatever columns your extractor expects
        (e.g., pegRNA, RTT, PBS, etc.).

        NOTE: This only adds engineered features. You still need to ensure the
        resulting df also has:
            - 'Correction_Type'
            - 'wide_initial_target'
            - 'wide_mutated_target'
        before calling prepare_data().
        """
        if self.seqfeat_extractor is None:
            raise ValueError(
                "seqfeat_extractor is None. Pass seqfeat_extractor=... "
                "when instantiating CodonPrimeModel."
            )

        df = raw_df.copy().reset_index(drop=True)

        # Apply your existing feature extractor (mutating df through each step)
        df = self.seqfeat_extractor.add_lengths(df)
        df = self.seqfeat_extractor.add_gc_features(df)
        df = self.seqfeat_extractor.add_tm_features(df)
        df = self.seqfeat_extractor.add_spcas9_score(df)
        df = self.seqfeat_extractor.add_Tm_Wallace(df)

        return df

    # ==========================
    #  FEATURE DF → DTENSOR
    # ==========================

    def _process_df(self, df: pd.DataFrame):
        """
        Preprocess df that already has seqfeat_xz + 'Correction_Type' +
        'wide_initial_target' / 'wide_mutated_target'.
        """
        #print("--- processing input data frame (CodonPrime) ---")
        df = df.copy().reset_index(drop=True)
        pe_seq_processor = PESeqProcessor()

        # One-hot encode correction types if not present
        if "correction_type_categ" not in df:
            #print("--- creating correction type categories ---")
            correction_categs = ["Deletion", "Insertion", "Replacement"]
            df["correction_type_categ"] = pd.Categorical(
                df["Correction_Type"], categories=correction_categs
            )
            correction_type_df = pd.get_dummies(
                df["correction_type_categ"], prefix="Correction", prefix_sep="_"
            )
            df = pd.concat([df, correction_type_df], axis=1)

        # seq_id if missing
        if "seq_id" not in df:
            #print("--- creating seq_id ---")
            df["seq_id"] = [f"seq_{i}" for i in range(df.shape[0])]

        # Align wide sequences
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

        # Merge alignment info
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
        )

        # NA checks
        check_na(proc_seq_init_df)
        check_na(proc_seq_mut_df)
        check_na(tdf)

        # Normalize your sequence-level features using FIXED seqfeat_xz
        normalizer = SeqFeatNormalizer(feature_list=self.seqfeat_list,scaler_instance=self.scaler_instance)
        norm_colnames = normalizer.normalize_cont_cols(df, suffix="_norm")

        return norm_colnames, df, proc_seq_init_df, num_init_cols, proc_seq_mut_df, num_mut_cols

    def _construct_datatensor(
        self,
        norm_colnames,
        df,
        proc_seq_init_df,
        num_init_cols,
        proc_seq_mut_df,
        num_mut_cols,
        y_ref=None,
    ):
        #print("--- creating datatensor ---")
        if y_ref is None:
            y_ref = []
        dtensor = create_datatensor(
            df,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            norm_colnames,
            window=self.wsize,
            y_ref=y_ref,
        )
        return dtensor

    def _construct_dloader(self, dtensor, batch_size: int):
        """
        Single model, single cell type → plain DataLoader.
        """
        #print("--- creating dataloader ---")
        dloader = DataLoader(
            dtensor,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            sampler=None,
        )
        return dloader

    # ==========================
    #  ENTRYPOINTS: DF → DATALOADER
    # ==========================

    # ==========================
    #  ENTRYPOINTS: DF → DATALOADER
    # ==========================

    def prepare_data(self, df: pd.DataFrame, y_ref=None, batch_size: int = 500):
        """
        Use when df ALREADY has all required columns, including:
            - engineered features for seqfeat_xz
            - 'Correction_Type'
            - 'wide_initial_target'
            - 'wide_mutated_target'

        It will:
            - align initial/mutated targets
            - one-hot encode correction type
            - normalize seqfeat_xz columns
            - create a DTensor
            - wrap it in a DataLoader
        """
        if y_ref is None:
            y_ref = []

        (
            norm_colnames,
            df_proc,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
        ) = self._process_df(df)

        dtensor = self._construct_datatensor(
            norm_colnames,
            df_proc,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols,
            y_ref=y_ref,
        )

        # 🟢 DEBUG: Inspect one dtensor sample
        #print("\n--- Inspecting one sample from dtensor ---")
        #sample = dtensor[0]
        #print(f"Number of items in sample: {len(sample)}")
        #for i, item in enumerate(sample):
        #    if torch.is_tensor(item):
        #        print(f"  Item {i}: tensor, shape={tuple(item.shape)}, dtype={item.dtype}")
        #    else:
        #        print(f"  Item {i}: type={type(item)}, value={item}")

        # Optionally verify seqlevel_feat tensor
        #print(f"seqlevel_feat shape: {dtensor.seqlevel_feat.shape}")
        #print(f"seqlevel_feat_colnames ({len(dtensor.seqlevel_feat_colnames)}): {dtensor.seqlevel_feat_colnames}\n")

        # Continue with standard DataLoader creation
        dloader = self._construct_dloader(dtensor, batch_size)
        return dloader

    def prepare_data_from_raw(
        self, raw_df: pd.DataFrame, y_ref=None, batch_size: int = 500
    ):
        """
        Start from pegRNA-level input (PBS / RTT / pegRNA seq, etc.).

        raw_df --(seqfeat_extractor)--> feature_df
                --(_process_df)--> dtensor --> DataLoader

        NOTE: seqfeat_extractor will add the engineered features (lengths, GC, Tm,
        SpCas9 score). You are still responsible for ensuring the resulting df
        has 'Correction_Type', 'wide_initial_target', 'wide_mutated_target'
        (same as in your training pipeline) before calling this method.
        """
        feature_df = self._build_feature_df_from_raw(raw_df)
        return self.prepare_data(
            df=feature_df,
            y_ref=y_ref,
            batch_size=batch_size,
        )

    # ==========================
    #  PREDICTION
    # ==========================

    def _run_prediction(self, dloader, y_ref=None):
        """
        Run CodonPrime inference over a DataLoader and return a predictions_df.

        Supports batches with or without y_val:

          with labels (dtensor built with y_ref):
            (X_init_nucl, X_init_proto, X_init_pbs, X_init_rt,
             X_mut_nucl, X_mut_pbs, X_mut_rt,
             x_init_len, x_mut_len,
             seqlevel_feat, y_val, dummy_idx, b_seqs_id)

          without labels (dtensor built with y_ref = []):
            (X_init_nucl, X_init_proto, X_init_pbs, X_init_rt,
             X_mut_nucl, X_mut_pbs, X_mut_rt,
             x_init_len, x_mut_len,
             seqlevel_feat, b_seqs_id)
        """
        assert self.models_dict is not None, "Call build_retrieve_models(model_dir) first."
        assert self.options is not None, "options must be loaded (from build_retrieve_models)."

        device = self.device
        fdtype = self.fdtype
        models_dict = self.models_dict
        options = self.options


        mask_gen = MaskGenerator()
        log1ptransform = options.get("log1ptransform", False)
        cell_types = options.get("datasets_name", ["HEK"])

        # If config has target_names/target_outcome, use them; otherwise default to index 0
        target_names = options.get("target_names", ['AAedit', 'NTedit'])
        target_outcome = options.get("target_outcome", 'AAedit')
        if target_names is not None and target_outcome is not None and target_outcome in target_names:
            outcome_indx = target_names.index(target_outcome)
        else:
            outcome_indx = 0

        all_pred = []
        all_true = []
        all_ids = []
        has_true = False

        with torch.no_grad():
            #for samples_batch in tqdm(dloader):
            for samples_batch in dloader:
                # with labels
                if len(samples_batch) == 12:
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
                        _,
                        b_seqs_id,
                    ) = samples_batch
                    has_y = True
                # without labels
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
                        f"Unexpected batch length {len(samples_batch)} for CodonPrime inference "
                        "(expected 11 or 12 items)."
                    )

                # to device / dtype
                seqlevel_feat = seqlevel_feat.type(fdtype).to(device)

                # seqfeat-only branch
                if self.seqfeat_only:
                    seqfeat_emb = models_dict["seqlevel_featembeder"](seqlevel_feat)
                    model_input = seqfeat_emb
                else:
                    # annotated embeddings
                    X_init_batch = models_dict["init_annot_embed"](
                        X_init_nucl.to(device),
                        X_init_proto.to(device),
                        X_init_pbs.to(device),
                        X_init_rt.to(device),
                    )
                    X_mut_batch = models_dict["mut_annot_embed"](
                        X_mut_nucl.to(device),
                        X_mut_pbs.to(device),
                        X_mut_rt.to(device),
                    )

                    # masks
                    x_init_m = mask_gen.create_content_mask(
                        (X_init_batch.shape[0], X_init_batch.shape[1]),
                        x_init_len,
                    ).to(device)

                    x_mut_m = mask_gen.create_content_mask(
                        (X_mut_batch.shape[0], X_mut_batch.shape[1]),
                        x_mut_len,
                    ).to(device)

                    # transformer encoders
                    _, z_init = models_dict["init_encoder"].forward_complete(
                        X_init_batch, x_init_len, requires_grad=False
                    )
                    _, z_mut = models_dict["mut_encoder"].forward_complete(
                        X_mut_batch, x_mut_len, requires_grad=False
                    )

                    # attention masks
                    init_mask = x_init_m[:, : z_init.shape[1]]
                    mut_mask = x_mut_m[:, : z_mut.shape[1]]

                    rt_init_mask = X_init_rt[:, : z_init.shape[1]].to(device)
                    rt_mut_mask = X_mut_rt[:, : z_mut.shape[1]].to(device)

                    # attention pooling
                    s_init_global, _ = models_dict["global_featemb_init_attn"](
                        z_init, mask=init_mask
                    )
                    s_init_local, _ = models_dict["local_featemb_init_attn"](
                        z_init, mask=rt_init_mask
                    )
                    s_mut_global, _ = models_dict["global_featemb_mut_attn"](
                        z_mut, mask=mut_mask
                    )
                    s_mut_local, _ = models_dict["local_featemb_mut_attn"](
                        z_mut, mask=rt_mut_mask
                    )

                    model_input = torch.cat(
                        [s_init_global, s_init_local, s_mut_global, s_mut_local],
                        dim=-1,
                    )

                    # optional sequence-level features
                    if options.get("use_seqfeat", True):
                        seq_feat_emb = models_dict["seqlevel_featembeder"](seqlevel_feat)
                        model_input = torch.cat([model_input, seq_feat_emb], dim=-1)

                # decoder
                y_hat_logit = models_dict["decoder"](model_input).squeeze(-1)  # (B,)

                # Undo log1p if used in training
                if log1ptransform:
                    y_pred = torch.expm1(y_hat_logit)
                else:
                    y_pred = y_hat_logit

                all_pred.extend(y_pred.cpu().tolist())
                all_ids.extend(list(b_seqs_id))

                # optional ground truth (assumed stored in original scale)
                if has_y:
                    y_batch_scaled = y_val.type(fdtype).to(device)
                    y_true = y_batch_scaled[:, outcome_indx]
                    all_true.extend(y_true.cpu().tolist())
                    has_true = True

        # Decide prediction column name(s)
        if y_ref is None:
            if target_outcome is not None:
                y_ref = [f"pred_{target_outcome}"]
            else:
                y_ref = ["pred_AAedit"]

        if has_true:
            predictions_df = build_predictions_df(
                all_ids,
                all_true,
                all_pred,
                y_ref_names=y_ref,
            )
        else:
            predictions_df = build_predictions_df(
                all_ids,
                None,
                all_pred,
                y_ref_names=y_ref,
            )

        return predictions_df


    def predict_from_dloader(self, dloader, model_dir, y_ref=None):
        """
        Load models from `model_dir` and run prediction on a DataLoader.
        Relies on self._run_prediction(dloader, y_ref).
        """
        # Build + load models and set self.models_dict / self.options
        self.build_retrieve_models(model_dir)

        # Now _run_prediction can access self.models_dict and self.options
        pred_df = self._run_prediction(dloader, y_ref=y_ref)
        return pred_df


    def predict_from_dloader_using_loaded_models(self, dloader, models_dict, options=None, y_ref=None):
        """
        Run prediction using models_dict (and optionally options) that are
        already loaded externally.
        """
        # Attach supplied models/options to self so _run_prediction can use them
        self.models_dict = models_dict
        if options is not None:
            self.options = options

        pred_df = self._run_prediction(dloader, y_ref=y_ref)
        return pred_df

    # ==========================
    #  UTILS
    # ==========================

    def visualize_seqs(self, df: pd.DataFrame, seqsids_lst):
        """
        Visualize aligned init/mut sequences for selected seq_id's.
        """
        out_tb = {}
        tseqids = set(seqsids_lst).intersection(set(df["seq_id"].unique()))

        #for tseqid in tqdm(tseqids):
        for tseqid in tseqids:
            out_tb[tseqid] = Viz_PESeqs().viz_align_initmut_seq(
                df,
                tseqid,
                wsize=self.wsize,
                return_type="html",
            )

        return out_tb
