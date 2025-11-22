"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

Run CodonPrime model training experiment.
"""
from __future__ import annotations
import json
import os
import pickle
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import optuna
import torch
import logging
from tqdm.auto import tqdm
import sys

logger = logging.getLogger(__name__)   # (1) no global basicConfig here per your request

# ----------------------------- Types & helpers (2) -----------------------------

BuildConfigFn = Callable[[list, Dict[str, Any]], Tuple[Dict[str, Any], Dict[str, Any]]]
TrainFn = Callable[..., None]
TestFn = Callable[..., None]


@dataclass
class RunResult:   # (5) structured return
    run_dir: str
    params: Dict[str, Any]
    trial_number: Optional[int]
    mode: str


# --------------------------------- Runner -------------------------------------

class ExperimentRunner:
    """
    Orchestrates train/eval for a single fold, with optional Optuna sweeps.

    This class does not assume a specific internal data layout; it only relies on:
      - `build_config_map_fn(hparam_list, experiment_options, **kwargs)` → (mconfig, options)
      - `train_fn(data_partition, config_map, train_val_dir, gpu_index, run_num, num_epochs, use_seqfeat)`
      - `test_fn(data_partition, config_map, train_val_dir, test_dir, run_num, gpu_index, num_epochs, use_seqfeat)`

    Notes on directory layout created by this runner:
      <repo_dir>/experiments/<experiment_name>/<mode>/train_val/run_<fold>[/trial_<n>]/...
    """

    def __init__(
        self,
        repo_dir: str,
        experiment_name: str,
        partitions_by_fold: Any,
        gpu_map: Dict[int, int],
        build_config_map_fn: BuildConfigFn,
        train_fn: TrainFn,
        test_fn: TestFn,
        fold: int = 0,
    ) -> None:
        self.repo_dir = repo_dir
        self.experiment_name = experiment_name
        self.partitions_by_fold = partitions_by_fold
        self.gpu_map = gpu_map
        self.build_config_map_fn = build_config_map_fn
        self.train_fn = train_fn
        self.test_fn = test_fn
        self.fold = fold

    # ------------------------ path helpers (3) ------------------------

    def _base_dir(self, mode: str) -> str:
        return os.path.join(
            self.repo_dir, "experiments", self.experiment_name, mode, "train_val", f"run_{self.fold}"
        )

    def get_run_dir(self, mode: str = "Optuna", trial_number: Optional[int] = None) -> str:
        base = self._base_dir(mode)
        return os.path.join(base, f"trial_{trial_number}") if trial_number is not None else base

    @staticmethod
    def _ensure_dir(path: str) -> None:
        os.makedirs(path, exist_ok=True)

    # --------------------------- reproducibility (7) ---------------------------

    @staticmethod
    def _set_seeds(seed: Optional[int]) -> None:
        if seed is None:
            return
        random.seed(seed)
        try:
            import numpy as np  # lazy import to avoid hard dependency if unused
            np.random.seed(seed)
        except Exception:
            pass
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # --------------------------- training core ---------------------------

    def train_with_params(
        self,
        params: Dict[str, Any],
        experiment_options: Dict[str, Any],
        trial_number: Optional[int],
        mode: str,
        seed: Optional[int] = 42,       # (7) default seed, can be overridden by caller
        save_params: bool = True,       # (4) save params/config snapshot to disk
    ) -> RunResult:
        """
        Trains once with the provided hyperparameters.

        Returns:
            RunResult with run_dir, params, trial_number, and mode.
        """
        # (7) optional seeding
        self._set_seeds(seed)

        # Meta options from params
        loss_func = params.get("loss_func", "MSEloss")
        use_seqfeat = params.get("use_seqfeat", True)
        num_epochs = params.get("num_epochs", 30)

        # Build config map (your build function expects a list in a specific order)
        config_map = self.build_config_map_fn(
            [
                params.get("embed_dim"),
                params.get("z_dim"),
                params.get("num_hidden_layers"),
                params.get("p_dropout"),
                params.get("num_heads"),
                params.get("ff_dim"),
                params.get("nonlin_func"),
                params.get("l2_reg"),
                params.get("batch_size"),
                params.get("num_epochs"),
            ],
            experiment_options,
            loss_func=loss_func,
        )

        # Determine run_dir
        run_dir = self.get_run_dir(mode=mode, trial_number=trial_number)
        self._ensure_dir(run_dir)
        logger.info("Training to run_dir=%s", run_dir)

        # (4) save a small snapshot of params so each run/trial is traceable
        if save_params:
            try:
                meta_dir = os.path.join(run_dir, "_meta")
                self._ensure_dir(meta_dir)
                with open(os.path.join(meta_dir, "params.json"), "w") as f:
                    # torch modules are not JSON-serializable, strip them
                    safe_params = {
                        k: (str(v) if "torch.nn" in str(type(v)) else v) for k, v in params.items()
                    }
                    json.dump(safe_params, f, indent=2)
                with open(os.path.join(meta_dir, "experiment_options.json"), "w") as f:
                    json.dump(self._json_safe(experiment_options), f, indent=2)
            except Exception as e:
                logger.warning("Failed to save params snapshot: %s", e)

        # Train
        self.train_fn(
            data_partition=self.partitions_by_fold,
            config_map=config_map,
            train_val_dir=run_dir,
            gpu_index=self.gpu_map[self.fold],
            run_num=self.fold,
            num_epochs=num_epochs,
            use_seqfeat=use_seqfeat,
        )

        return RunResult(run_dir=run_dir, params=params, trial_number=trial_number, mode=mode)

    # --------------------------- public entrypoints ---------------------------

    def run_once(
        self,
        params: Dict[str, Any],
        experiment_options: Optional[Dict[str, Any]] = None,
        trial_number: Optional[int] = None,
        run_test: bool = True,
        seed: Optional[int] = 42,
    ) -> RunResult:
        """
        Single training run (no Optuna). Optionally triggers test afterward.
        """
        if experiment_options is None:
            # You said you provide this factory from your notebook/code.
            # We just call it if present in scope.
            experiment_options = make_experiment_options()  # type: ignore[name-defined]

        mode = "NoOptuna"
        result = self.train_with_params(params, experiment_options, trial_number, mode=mode, seed=seed)

        if run_test and "test" in self.partitions_by_fold:
            logger.info("[Info] Running test after training for fold %s", self.fold)
            self.test_model(result.run_dir)
        else:
            logger.info("[Info] Skipping test for fold %s (no test data or run_test=False)", self.fold)

        return result

    def run_optuna(
        self,
        n_trials: int,
        search_space: Dict[str, Callable[[optuna.trial.Trial], Any]],
        fixed: Dict[str, Any],
        make_experiment_options: Callable[[], Dict[str, Any]],
        run_test: bool = True,
        seed: Optional[int] = 42,
    ) -> Tuple[float, Dict[str, Any], optuna.Study]:
        """
        Runs Optuna HPO over the provided search space.

        Returns:
            (best_value, best_params, study)
        """
        mode = "Optuna"

        def objective(trial: optuna.trial.Trial) -> float:
            try:
                # Sample + fixed hyperparameters
                params = {k: fn(trial) for k, fn in search_space.items()}
                params.update(fixed)
                experiment_options = make_experiment_options()

                # Train this trial
                result = self.train_with_params(
                    params=params,
                    experiment_options=experiment_options,
                    trial_number=trial.number,
                    mode=mode,
                    seed=seed,
                )

                # (6) robust score loading
                score_path = os.path.join(result.run_dir, "score_validation.pkl")
                if not os.path.exists(score_path):
                    logger.warning("Score file not found at %s; returning -1.0", score_path)
                    return -1.0

                with open(score_path, "rb") as f:
                    score_obj = pickle.load(f)

                # prefer pearson_corr; fallback if absent
                value = getattr(score_obj, "pearson_corr", None)
                if value is None:
                    value = getattr(score_obj, "spearman_corr", -1.0)
                return float(value)
            except Exception as e:
                # (6) make trial robust to unexpected errors
                logger.exception("Trial %s failed with exception; returning -1.0", trial.number)
                return -1.0
                
        def log_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            logger.info(
                "[Trial %s] value=%.4f params=%s",
                trial.number,
                trial.value if trial.value is not None else float("nan"),
                trial.params,
            )

        # Create & run Optuna study (6)
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(
            direction="maximize",
            study_name=f"{mode}_run_{self.fold}",
            sampler=sampler,
        )
        pbar = tqdm(total=n_trials, desc=f"Optuna (fold {self.fold})", file=sys.stdout)

        def progress_callback(study, trial):
            pbar.update(1)  # advance one step per finished trial
            # Optional: show trial value inline
            if trial.value is not None:
                pbar.set_postfix({"last_val": f"{trial.value:.4f}"})

        study.optimize(objective, n_trials=n_trials, callbacks=[log_callback, progress_callback])

        pbar.close()

        # Persist study results (4)
        exp_dir = self._base_dir(mode)
        self._ensure_dir(exp_dir)
        try:
            df = study.trials_dataframe()
            df.to_csv(os.path.join(exp_dir, "optuna_results.csv"), index=False)

            top5 = df.sort_values("value", ascending=False).head(5)
            with open(os.path.join(exp_dir, "optuna_top5.txt"), "w") as f:
                f.write("Top 5 Trials:\n")
                f.write(top5.to_string(index=False))
        except Exception as e:
            logger.warning("Failed to persist optuna artifacts: %s", e)

        # Optional test on best trial
        if run_test and "test" in self.partitions_by_fold and study.best_trial is not None:
            logger.info("[Info] Running test on best trial=%s for fold %s", study.best_trial.number, self.fold)
            best_run_dir = self.get_run_dir(mode=mode, trial_number=study.best_trial.number)
            self.test_model(best_run_dir)
        else:
            logger.info("[Info] Skipping test on best trial (no test data or disabled)")

        best_val = float(study.best_value) if study.best_value is not None else -1.0
        best_run_dir = self.get_run_dir(mode=mode, trial_number=study.best_trial.number)
        return  best_val, best_run_dir, study.best_trial.params, study.best_trial.number, mode

    # ------------------------------- testing -------------------------------

    def test_model(
        self,
        run_dir: str,
        experiment_options: Optional[Dict[str, Any]] = None,
        test_partition: Optional[Any] = None,
        test_epochs: int = 1,
    ) -> None:
        """
        Evaluate on the test dataset using the trained model stored in `run_dir`.

        We expect:
          - <run_dir>/config/mconfig.pkl
          - <run_dir>/config/exp_options.pkl
          - <run_dir>/model_statedict/
        Test outputs are written into the analogous <...>/test/... path.
        """
        config_dir = os.path.join(run_dir, "config")
        mconfig_path = os.path.join(config_dir, "mconfig.pkl")
        options_path = os.path.join(config_dir, "exp_options.pkl")

        if not os.path.exists(mconfig_path):
            raise FileNotFoundError(f"[Error] mconfig.pkl not found at: {mconfig_path}")
        if not os.path.exists(options_path):
            raise FileNotFoundError(f"[Error] exp_options.pkl not found at: {options_path}")

        with open(mconfig_path, "rb") as f:
            mconfig = pickle.load(f)
        with open(options_path, "rb") as f:
            options = pickle.load(f)

        config_map = (mconfig, options)
        logger.info("[Testing] Loaded mconfig & options from: %s", config_dir)

        if test_partition is None:
            test_partition = self.partitions_by_fold  # you said runner stores a single-fold partition

        # Ensure trained weights exist
        state_dict_pth = os.path.join(run_dir, "model_statedict")
        if not os.path.isdir(state_dict_pth):
            raise FileNotFoundError(f"[Error] Trained model not found at: {state_dict_pth}")

        # Switch /train_val/ → /test/
        test_output_dir = run_dir.replace(f"{os.sep}train_val{os.sep}", f"{os.sep}test{os.sep}")
        self._ensure_dir(test_output_dir)

        # Call your provided test function (kept compatible with your signature)
        self.test_fn(
            data_partition=test_partition,
            config_map=config_map,
            train_val_dir=run_dir,       # where statedict lives
            test_dir=test_output_dir,    # where test outputs should go
            gpu_index=self.gpu_map[self.fold],
            run_num=self.fold,
            num_epochs=test_epochs,      # usually 1; your function just sets options['num_epochs']
            use_seqfeat=options.get("use_seqfeat", True),
        )

    # ------------------------------ utils ------------------------------

    @staticmethod
    def _json_safe(obj: Any) -> Any:
        """Make basic Python containers JSON-serializable; fallback to str()."""
        try:
            json.dumps(obj)
            return obj
        except Exception:
            if isinstance(obj, dict):
                return {k: ExperimentRunner._json_safe(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [ExperimentRunner._json_safe(v) for v in obj]
            return str(obj)
