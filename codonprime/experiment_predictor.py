import os
import torch
import pandas as pd
from types import SimpleNamespace
from scipy.stats import pearsonr, spearmanr

from .data_preprocess import PESeqProcessor
from .dataset import create_datatensor
from .utils import MinMaxNormalizer, SeqFeatNormalizer, MaskGenerator, ReaderWriter
from .model import build_codonPrime_model
from .experiment_runner import test_run_codonPrime_per_fold


def build_external_partition(df, mconfig, options, model_name):
    """
    Convert external dataframe to test partition suitable for model prediction.
    """
    wsize = options.get("wsize", 200)
    target_outcome = options.get("target_outcome", "averageedited")
    y_ref = [target_outcome] if target_outcome in df.columns else []

    df = df.copy().reset_index(drop=True)
    if "seq_id" not in df.columns:
        df["seq_id"] = [f"seq_{i}" for i in range(len(df))]

    pe = PESeqProcessor()
    tdf, init_df, n_init, mut_df, n_mut = pe.process_init_mut_seqs(
        df, "wide_initial_target", "wide_mutated_target", align_symbol=2
    )

    df = pd.merge(
        df,
        tdf[["seq_id", "wide_initial_target_align", "wide_mutated_target_align"]],
        on="seq_id",
        how="left"
    )

    if model_name.lower() == "codonprime":
        normalizer = SeqFeatNormalizer()
    elif model_name.lower() == "pridict":
        normalizer = MinMaxNormalizer(
            include_MFE=options.get("include_MFE", True),
            include_addendumfeat=options.get("include_addendumfeat", True),
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    norm_colnames = options.get("norm_colnames")
    if norm_colnames is None:
        blocked = {
            "wide_initial_target", "wide_mutated_target",
            "wide_initial_target_align", "wide_mutated_target_align"
        }
        norm_colnames = [
            col for col in df.columns
            if col not in blocked and pd.api.types.is_numeric_dtype(df[col])
        ]
        norm_colnames = normalizer.normalize_cont_cols(df, suffix="_norm")

    dtensor = create_datatensor(
        df=df,
        proc_seq_init_df=init_df, num_init_cols=n_init,
        proc_seq_mut_df=mut_df,   num_mut_cols=n_mut,
        norm_colnames=norm_colnames,
        window=wsize,
        y_ref=y_ref
    )

    return {"test": SimpleNamespace(pe_datatensor=dtensor)}


def predict_model_on_external_data(
    df_external: pd.DataFrame,
    run_dir: str,
    dataset_name: str = "external",
    model_name: str = "CodonPrime",
    gpu_index: int = 0,
    num_epochs: int = 1
) -> pd.DataFrame:
    """
    Predicts on external df using trained model at run_dir. Returns prediction DataFrame.
    """
    # Load config and options
    config_dir = os.path.join(run_dir, "config")
    mconfig = ReaderWriter.read_data(os.path.join(config_dir, "mconfig.pkl"))
    options = ReaderWriter.read_data(os.path.join(config_dir, "exp_options.pkl"))
    options["train_flag"] = False
    options["num_epochs"] = num_epochs
    options["use_seqfeat"] = options.get("use_seqfeat", True)
    options["model_name"] = "CodonPrime"
    options["target_outcome"] = options.get("target_outcome", "AAedit")

    # Set directories
    run_num = run_dir.rstrip("/").split("_")[-1]
    test_dir = run_dir.replace("train_val", f"predict_{dataset_name}")

    # Build test partition
    partition = build_external_partition(df_external, mconfig, options, model_name)

    # Predict using test_run_codonPrime_per_fold
    test_run_codonPrime_per_fold(
        data_partition=partition,
        config_map=(mconfig, options),
        train_val_dir=run_dir,
        test_dir=test_dir,
        run_num=run_num,
        gpu_index=gpu_index,
        num_epochs=num_epochs,
        use_seqfeat=options["use_seqfeat"]
    )

    # Load predictions
    pred_csv = os.path.join(test_dir, f"predictions_test.csv")
    pred_df = pd.read_csv(pred_csv)

    # If y_ref exists, evaluate
    target_col = options["target_outcome"]
    if target_col in df_external.columns:
        merged = pd.merge(df_external, pred_df, on="seq_id", how="left")
        y_true = merged[target_col].values
        y_pred = merged[f"pred_{target_col}"].values
        pearson = pearsonr(y_true, y_pred)[0]
        spearman = spearmanr(y_true, y_pred)[0]
        print(f"[{dataset_name}] Pearson: {pearson:.4f} | Spearman: {spearman:.4f}")
        pred_df[f"true_{target_col}"] = y_true

    return pred_df

import os
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import numpy as np
from typing import List, Union, Tuple

def predict_model_on_external_data_multi(
    df_external: pd.DataFrame,
    base_run_dir: str,
    dataset_name: str = "external",
    model_name: str = "CodonPrime",
    run_nums: List[int] = [0, 1, 2, 3, 4],
    gpu_index: int = 0,
    num_epochs: int = 1,
    return_all: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Run prediction on external data across multiple trained models (e.g., CV folds).
    Optionally average predictions. Returns final dataframe and correlation metrics.
    """
    from .experiment_predictor import predict_model_on_external_data  # make sure this import is correct

    all_preds = []
    metrics = []

    for run_num in run_nums:
        run_dir = os.path.join(base_run_dir, f"run_{run_num}")
        pred_df = predict_model_on_external_data(
            df_external=df_external,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_name=model_name,
            gpu_index=gpu_index,
            num_epochs=num_epochs
        )

        pred_col = f"pred_run{run_num}"
        pred_df = pred_df.rename(columns={f"pred_averageedited": pred_col})
        all_preds.append(pred_df.set_index("seq_id")[pred_col])

        # Evaluate if ground truth is present
        if "averageedited" in pred_df.columns:
            y_true = pred_df.set_index("seq_id").loc[:, "averageedited"].values
            y_pred = pred_df.set_index("seq_id").loc[:, pred_col].values

            pearson_coef, pearson_p = pearsonr(y_true, y_pred)
            spearman_coef, spearman_p = spearmanr(y_true, y_pred)

            print(f"[Run {run_num}] Pearson: {pearson_coef:.4f} (p={pearson_p:.2e}) | Spearman: {spearman_coef:.4f} (p={spearman_p:.2e})")
            metrics.append({
                "run": run_num,
                "pearson": pearson_coef,
                "pearson_p": pearson_p,
                "spearman": spearman_coef,
                "spearman_p": spearman_p
            })

    # Merge predictions across folds
    merged_preds = pd.concat(all_preds, axis=1)
    merged_preds["pred_averageedited"] = merged_preds.mean(axis=1)
    merged_preds.reset_index(inplace=True)

    # Merge with original df
    result_df = pd.merge(df_external, merged_preds, on="seq_id", how="left")

    # Evaluate ensemble if ground truth exists
    if "averageedited" in result_df.columns:
        y_true = result_df["averageedited"].values
        y_pred = result_df["pred_averageedited"].values

        pearson_coef, pearson_p = pearsonr(y_true, y_pred)
        spearman_coef, spearman_p = spearmanr(y_true, y_pred)

        print(f"[Ensemble {dataset_name}] Pearson: {pearson_coef:.4f} (p={pearson_p:.2e}) | Spearman: {spearman_coef:.4f} (p={spearman_p:.2e})")
        metrics.append({
            "run": "ensemble",
            "pearson": pearson_coef,
            "pearson_p": pearson_p,
            "spearman": spearman_coef,
            "spearman_p": spearman_p
        })

    metrics_df = pd.DataFrame(metrics)

    if return_all:
        return result_df, merged_preds, metrics_df
    else:
        return result_df


from mymodule import predict_model_on_external_data

pred_df = predict_model_on_external_data(
    df_external=my_df,
    run_dir="results/train_val/CodonPrime/run_0",
    dataset_name="PDX_aug2025",
    model_name="CodonPrime"
)