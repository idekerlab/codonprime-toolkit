"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

CodonPrime experiment runner (CLI).

This script provides a command-line interface to launch CodonPrime model
training, validation, and testing across multiple folds. It supports parallel
fold execution, Optuna-based hyperparameter tuning, and experiment tracking
through the ExperimentRunner framework.
"""
import argparse
import os
import torch
from multiprocessing import Process

from .experiment_runner import *
from .data_preprocess import *
from .dataset import *
from .run_workflow import *

import warnings
from Bio import BiopythonDeprecationWarning
warnings.filterwarnings("ignore", category=BiopythonDeprecationWarning)

import logging
import sys

# -------------------------------
# Global logging config
# -------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),   # INFO+ → stdout (captured by SLURM --output)
    ]
)
logger = logging.getLogger(__name__)   # this module's logger


# -------------------------------
# Optuna search space helpers
# -------------------------------
def default_search_space():
    return {
        "embed_dim": {"type": "categorical", "choices": [64, 128, 256, 512]},
        "ff_dim": {"type": "categorical", "choices": [128, 256, 512, 1024]},
        "num_hidden_layers": {"type": "int", "low": 1, "high": 4},
        "num_heads": {"type": "categorical", "choices": [2, 4]},
        "p_dropout": {"type": "float", "low": 0.0, "high": 0.4},
        "l2_reg": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True},
        "batch_size": {"type": "categorical", "choices": [32, 64, 128, 512]},
    }


def convert_to_suggest_fns(space_dict):
    def get_fn(name, spec):
        if spec["type"] == "categorical":
            return lambda trial: trial.suggest_categorical(name, spec["choices"])
        elif spec["type"] == "int":
            return lambda trial: trial.suggest_int(name, spec["low"], spec["high"])
        elif spec["type"] == "float":
            return lambda trial: trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        else:
            raise ValueError(f"Unsupported type: {spec['type']}")
    return {name: get_fn(name, spec) for name, spec in space_dict.items()}


# -------------------------------
# Experiment setup
# -------------------------------
def _nonlin_from_str(name: str):
    name = (name or "relu").lower()
    if name == "relu":
        return torch.nn.ReLU(inplace=True)
    elif name == "gelu":
        return torch.nn.GELU()
    else:
        raise ValueError(f"Unsupported nonlin_func: {name}")


def make_experiment_options(
    experiment_name: str,
    model_name: str,
    assemb_opt: str,
    fold_partition,
    wsize: int,
    target_names: list,
    target_outcome: str,
    datasets_name: list,
    loader_mode: str,
    run_num: int,
    log1ptransform: bool,
    *,  # everything after this must be keyword-only
    # surfaced training knobs (echoed for builders/logging)
    loss_func: str = "MSEloss",
    use_seqfeat: bool = True,
    num_epochs: int = 20,
    z_dim: int = 32,
    nonlin_func = torch.nn.ReLU(inplace=True),
):
    train_partition = fold_partition["train"]
    seqlevel_featdim = len(train_partition.pe_datatensor.seqlevel_feat_colnames)

    num_outcomes = len(target_names)

    # optional safety check
    if target_outcome not in target_names:
        raise ValueError(
            f"target_outcome '{target_outcome}' not found in target_names {target_names}"
        )

    return {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "annot_embed": 8,
        "assemb_opt": assemb_opt,
        "loader_mode": loader_mode,
        "run_num": run_num,
        "fdtype": torch.float32,
        "wsize": wsize,
        "datasets_name": datasets_name,
        "target_names": target_names,
        "target_outcome": target_outcome,
        "num_outcomes": num_outcomes,
        "log1ptransform": log1ptransform,   # <- consistent key
        "seqlevel_featdim": seqlevel_featdim,

        # echoed training knobs for downstream use/logging
        "loss_func": loss_func,
        "use_seqfeat": use_seqfeat,
        "num_epochs": num_epochs,
        "z_dim": z_dim,
        "nonlin_func": nonlin_func,
        "nonlin_func_name": "relu" if isinstance(nonlin_func, torch.nn.ReLU) else "gelu",
    }


# -------------------------------
# Train one fold
# -------------------------------
def train_one_fold(
    fold,
    repo_dir,
    fold_partition,
    run_gpu_map,
    use_optuna,
    n_trials,
    run_test,
    args
):
    # If you want to pin GPU per process, uncomment:
    # if torch.cuda.is_available():
    #     torch.cuda.set_device(run_gpu_map[fold])

    logger.info("=== Starting fold %d (use_optuna=%s, n_trials=%d) ===", fold, use_optuna, n_trials)

    nonlin_obj = _nonlin_from_str(args.nonlin_func)

    experiment_options = make_experiment_options(
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        assemb_opt=args.assemb_opt,
        fold_partition=fold_partition,
        wsize=args.wsize,
        target_names=args.target_names,
        target_outcome=args.target_outcome,
        datasets_name=args.datasets_name,
        loader_mode=args.loader_mode,
        run_num=fold,
        log1ptransform=args.log1ptransform,   # <- consistent usage
        loss_func=args.loss_func,
        use_seqfeat=args.use_seqfeat,
        num_epochs=args.num_epochs,
        z_dim=args.z_dim,
        nonlin_func=nonlin_obj,
    )

    runner = ExperimentRunner(
        repo_dir=repo_dir,
        experiment_name=experiment_options["experiment_name"],
        partitions_by_fold=fold_partition,
        gpu_map=run_gpu_map,
        build_config_map_fn=build_config_map,
        train_fn=train_val_run_codonPrime_per_fold,
        test_fn=test_run_codonPrime_per_fold,
        fold=fold,
    )

    if use_optuna:
        runner.run_optuna(
            n_trials=n_trials,
            search_space=convert_to_suggest_fns(default_search_space()),
            fixed={
                "loss_func": args.loss_func,
                "use_seqfeat": args.use_seqfeat,
                "num_epochs": args.num_epochs,
                "z_dim": args.z_dim,
                "nonlin_func": nonlin_obj,
            },
            make_experiment_options=lambda: experiment_options,
            run_test=run_test,
        )
    else:
        runner.run_once(
            params={
                "embed_dim": 256,
                "z_dim": args.z_dim,
                "num_hidden_layers": 2,
                "p_dropout": 0.1,
                "num_heads": 4,
                "ff_dim": 512,
                "nonlin_func": nonlin_obj,
                "l2_reg": 1e-4,
                "batch_size": 128,
                "loss_func": args.loss_func,
                "use_seqfeat": args.use_seqfeat,
                "num_epochs": args.num_epochs,
            },
            experiment_options=experiment_options,
            run_test=run_test,
        )

    logger.info("=== Finished fold %d ===", fold)


# -------------------------------
# Main function for CLI
# -------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--model_name", choices=["PE_transformer", "PE_transformer_multi_task"], required=True)
    parser.add_argument("--dpartitions", required=True)
    parser.add_argument("--dtensor", required=True)
    parser.add_argument("--wsize", type=int, default=200)

    # surfaced training knobs
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--z_dim", type=int, default=32)
    parser.add_argument("--loss_func", choices=["MSEloss", "L1loss"], default="MSEloss")
    # boolean with default True + override flag
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--use_seqfeat", dest="use_seqfeat", action="store_true", default=True)
    g.add_argument("--no_use_seqfeat", dest="use_seqfeat", action="store_false")
    parser.add_argument("--nonlin_func", choices=["relu", "gelu"], default="relu")

    # targets
    parser.add_argument(
        "--target_names",
        nargs="+",
        default=["AAedit", "NTedit"],
        help="One or more target names (space-separated)."
    )
    parser.add_argument("--target_outcome", default="AAedit", help="Must be one of --target_names")

    parser.add_argument("--datasets_name", nargs="+", default=["HEK"])
    parser.add_argument("--loader_mode", choices=["cycle", "concat"], default="cycle")
    parser.add_argument("--assemb_opt", choices=["add", "stack"], default="stack")
    parser.add_argument("--log1ptransform", action="store_true")  # <- consistent flag name

    parser.add_argument("--use_optuna", action="store_true")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--run_test", action="store_true")

    args = parser.parse_args()

    logger.info("=== Starting all folds (use_optuna=%s, n_trials=%d) ===", args.use_optuna, args.n_trials)

    repo_dir = os.getcwd()
    data_partitions = ReaderWriter.read_data(args.dpartitions)
    dtensor = ReaderWriter.read_data(args.dtensor)
    dtensor_partitions = generate_partition_datatensor(dtensor, data_partitions)

    # Validate targets early (user-friendly error before training starts)
    if args.target_outcome not in args.target_names:
        raise ValueError(f"--target_outcome '{args.target_outcome}' must be in --target_names {args.target_names}")

    # Robust GPU map: work even if CUDA is not available
    device_count = torch.cuda.device_count()
    if device_count == 0:
        run_gpu_map = {i: 0 for i in range(5)}  # all folds map to "cpu"/device 0 context
    else:
        run_gpu_map = {i: i % device_count for i in range(5)}

    # Launch folds 0-3 in parallel
    processes = []
    for fold in range(4):
        p = Process(
            target=train_one_fold,
            args=(
                fold,
                repo_dir,
                dtensor_partitions[fold],
                run_gpu_map,
                args.use_optuna,
                args.n_trials,
                args.run_test,
                args,
            ),
        )
        p.start()
        processes.append(p)

    # Join parallel folds
    for p in processes:
        p.join()

    # Fold 4 runs in main process (blocking)
    train_one_fold(
        fold=4,
        repo_dir=repo_dir,
        fold_partition=dtensor_partitions[4],
        run_gpu_map=run_gpu_map,
        use_optuna=args.use_optuna,
        n_trials=args.n_trials,
        run_test=args.run_test,
        args=args,
    )

    logger.info("=== Finished all folds ===")


if __name__ == "__main__":
    main()
