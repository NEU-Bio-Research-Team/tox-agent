"""Compact regressors used by the sequence-only SAIR model tournament."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


class _TwoTowerNetwork(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        ligand_dim: int,
        hidden_dim: int,
        interaction: str,
    ) -> None:
        super().__init__()
        if not 0 < ligand_dim < input_dim:
            raise ValueError("ligand_dim must split ligand and protein features")
        if interaction not in {"concat", "gated"}:
            raise ValueError("interaction must be 'concat' or 'gated'")
        tower_dim = max(16, hidden_dim // 2)
        self.ligand_dim = ligand_dim
        self.interaction = interaction
        self.ligand_tower = torch.nn.Sequential(
            torch.nn.Linear(ligand_dim, tower_dim),
            torch.nn.LayerNorm(tower_dim),
            torch.nn.SiLU(),
        )
        self.protein_tower = torch.nn.Sequential(
            torch.nn.Linear(input_dim - ligand_dim, tower_dim),
            torch.nn.LayerNorm(tower_dim),
            torch.nn.SiLU(),
        )
        combined_dim = tower_dim * (3 if interaction == "gated" else 2)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(combined_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, features):
        ligand = self.ligand_tower(features[:, : self.ligand_dim])
        protein = self.protein_tower(features[:, self.ligand_dim :])
        blocks = [ligand, protein]
        if self.interaction == "gated":
            blocks.append(ligand * protein)
        return self.head(torch.cat(blocks, dim=1))


class Regressor:
    def fit(
        self,
        train_features,
        train_labels: np.ndarray,
        validation_features,
        validation_labels: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        raise NotImplementedError

    def predict(self, features) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass
class HgbRegressor(Regressor):
    seed: int = 17
    max_iter: int = 400
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31

    def __post_init__(self) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed,
        )

    @staticmethod
    def _dense(features) -> np.ndarray:
        from scipy import sparse

        value = features.toarray() if sparse.issparse(features) else np.asarray(features)
        return value.astype(np.float32, copy=False)

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        del validation_features, validation_labels
        self.model.fit(
            self._dense(train_features),
            train_labels,
            sample_weight=sample_weight,
        )

    def predict(self, features) -> np.ndarray:
        return np.asarray(self.model.predict(self._dense(features)), dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "HistGradientBoostingRegressor",
            "seed": self.seed,
            "max_iter": self.max_iter,
            "learning_rate": self.learning_rate,
            "max_leaf_nodes": self.max_leaf_nodes,
        }


@dataclass
class LightGbmRegressor(Regressor):
    seed: int = 17
    n_estimators: int = 2000
    learning_rate: float = 0.03
    num_leaves: int = 63
    min_child_samples: int = 50
    subsample: float = 0.9
    colsample_bytree: float = 0.7
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100

    def __post_init__(self) -> None:
        import lightgbm as lgb

        self.model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        import lightgbm as lgb

        self.model.fit(
            train_features,
            train_labels,
            sample_weight=sample_weight,
            eval_set=[(validation_features, validation_labels)],
            eval_metric="l1",
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

    def predict(self, features) -> np.ndarray:
        best_iteration = getattr(self.model, "best_iteration_", None)
        return np.asarray(
            self.model.booster_.predict(features, num_iteration=best_iteration),
            dtype=np.float64,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "LGBMRegressor",
            "seed": self.seed,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": getattr(self.model, "best_iteration_", None),
        }


@dataclass
class LightGbmActivityClassifier:
    seed: int = 17
    n_estimators: int = 2000
    learning_rate: float = 0.03
    num_leaves: int = 63
    min_child_samples: int = 50
    subsample: float = 0.9
    colsample_bytree: float = 0.7
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100

    def __post_init__(self) -> None:
        import lightgbm as lgb

        self.model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        import lightgbm as lgb

        self.model.fit(
            train_features,
            train_labels,
            sample_weight=sample_weight,
            eval_set=[(validation_features, validation_labels)],
            eval_metric="average_precision",
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

    def predict_score(self, features) -> np.ndarray:
        best_iteration = getattr(self.model, "best_iteration_", None)
        return np.asarray(
            self.model.booster_.predict(features, num_iteration=best_iteration),
            dtype=np.float64,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "classifier": "LGBMClassifier",
            "seed": self.seed,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": getattr(self.model, "best_iteration_", None),
        }


@dataclass
class XgboostRegressor(Regressor):
    seed: int = 17
    objective: str = "reg:absoluteerror"
    n_estimators: int = 3000
    learning_rate: float = 0.03
    max_depth: int = 6
    min_child_weight: float = 20.0
    subsample: float = 0.8
    colsample_bytree: float = 0.7
    reg_alpha: float = 0.1
    reg_lambda: float = 5.0
    max_bin: int = 256
    early_stopping_rounds: int = 100
    device: str = "cpu"
    fitted_base_score: float | None = None

    def __post_init__(self) -> None:
        from xgboost import XGBRegressor

        self.model = XGBRegressor(
            objective=self.objective,
            eval_metric="mae",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            max_bin=self.max_bin,
            tree_method="hist",
            device=self.device,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.seed,
            n_jobs=-1,
            verbosity=0,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        if self.objective == "reg:pseudohubererror":
            self.fitted_base_score = float(np.median(train_labels))
            self.model.set_params(
                base_score=self.fitted_base_score,
                huber_slope=1.0,
            )
        self.model.fit(
            train_features,
            train_labels,
            sample_weight=sample_weight,
            eval_set=[(validation_features, validation_labels)],
            verbose=False,
        )

    def predict(self, features) -> np.ndarray:
        return np.asarray(self.model.predict(features), dtype=np.float64)

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "XGBRegressor",
            "seed": self.seed,
            "objective": self.objective,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "max_bin": self.max_bin,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": getattr(self.model, "best_iteration", None),
            "device": self.device,
            "fitted_base_score": self.fitted_base_score,
        }


@dataclass
class CatBoostSequenceRegressor(Regressor):
    seed: int = 17
    loss_function: str = "MAE"
    iterations: int = 2500
    learning_rate: float = 0.03
    depth: int = 8
    l2_leaf_reg: float = 5.0
    random_strength: float = 1.0
    early_stopping_rounds: int = 100
    task_type: str = "CPU"
    target_offset: float = 0.0

    def __post_init__(self) -> None:
        from catboost import CatBoostRegressor

        self.model = CatBoostRegressor(
            loss_function=self.loss_function,
            eval_metric="MAE",
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            random_seed=self.seed,
            task_type=self.task_type,
            boost_from_average=self.loss_function == "MAE",
            thread_count=-1,
            allow_writing_files=False,
            verbose=False,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        train_target = np.asarray(train_labels, dtype=np.float64)
        validation_target = np.asarray(validation_labels, dtype=np.float64)
        if self.loss_function.startswith("Huber"):
            self.target_offset = float(np.median(train_target))
            train_target = train_target - self.target_offset
            validation_target = validation_target - self.target_offset
        self.model.fit(
            train_features,
            train_target,
            sample_weight=sample_weight,
            eval_set=(validation_features, validation_target),
            use_best_model=True,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False,
        )

    def predict(self, features) -> np.ndarray:
        return np.asarray(self.model.predict(features), dtype=np.float64) + self.target_offset

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "CatBoostRegressor",
            "seed": self.seed,
            "loss_function": self.loss_function,
            "iterations": self.iterations,
            "learning_rate": self.learning_rate,
            "depth": self.depth,
            "l2_leaf_reg": self.l2_leaf_reg,
            "random_strength": self.random_strength,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": self.model.get_best_iteration(),
            "task_type": self.task_type,
            "boost_from_average": self.loss_function == "MAE",
            "target_offset": self.target_offset,
        }


class _ScaledSparseRegressor(Regressor):
    model: Any
    scaler: Any

    def _fit_scaled(
        self,
        train_features,
        train_labels,
        *,
        sample_weight=None,
    ) -> None:
        from sklearn.preprocessing import MaxAbsScaler

        self.scaler = MaxAbsScaler().fit(train_features)
        scaled = self.scaler.transform(train_features)
        self.model.fit(scaled, train_labels, sample_weight=sample_weight)

    def predict(self, features) -> np.ndarray:
        return np.asarray(
            self.model.predict(self.scaler.transform(features)),
            dtype=np.float64,
        )


@dataclass
class LinearSvrRegressor(_ScaledSparseRegressor):
    seed: int = 17
    c: float = 1.0
    epsilon: float = 0.1
    max_iter: int = 10_000
    tolerance: float = 1e-4

    def __post_init__(self) -> None:
        from sklearn.svm import LinearSVR

        self.scaler = None
        self.model = LinearSVR(
            C=self.c,
            epsilon=self.epsilon,
            loss="squared_epsilon_insensitive",
            dual="auto",
            max_iter=self.max_iter,
            tol=self.tolerance,
            random_state=self.seed,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        del validation_features, validation_labels
        self._fit_scaled(train_features, train_labels, sample_weight=sample_weight)

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "LinearSVR",
            "seed": self.seed,
            "C": self.c,
            "epsilon": self.epsilon,
            "loss": "squared_epsilon_insensitive",
            "dual": "auto",
            "max_iter": self.max_iter,
            "tol": self.tolerance,
            "n_iter": int(self.model.n_iter_),
            "scaler": "MaxAbsScaler",
        }


@dataclass
class SgdSequenceRegressor(_ScaledSparseRegressor):
    seed: int = 17
    loss: str = "huber"
    alpha: float = 1e-4
    epsilon: float = 0.1
    max_iter: int = 2000
    tolerance: float = 1e-4

    def __post_init__(self) -> None:
        from sklearn.linear_model import SGDRegressor

        self.scaler = None
        self.model = SGDRegressor(
            loss=self.loss,
            penalty="l2",
            alpha=self.alpha,
            epsilon=self.epsilon,
            max_iter=self.max_iter,
            tol=self.tolerance,
            average=True,
            early_stopping=False,
            random_state=self.seed,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        del validation_features, validation_labels
        self._fit_scaled(train_features, train_labels, sample_weight=sample_weight)

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "SGDRegressor",
            "seed": self.seed,
            "loss": self.loss,
            "penalty": "l2",
            "alpha": self.alpha,
            "epsilon": self.epsilon,
            "average": True,
            "max_iter": self.max_iter,
            "tol": self.tolerance,
            "n_iter": int(self.model.n_iter_),
            "scaler": "MaxAbsScaler",
        }


@dataclass
class RbfSvrRegressor(_ScaledSparseRegressor):
    c: float = 10.0
    epsilon: float = 0.1
    cache_size_mb: float = 8192.0
    max_iter: int = 200_000

    def __post_init__(self) -> None:
        from sklearn.svm import SVR

        self.scaler = None
        self.model = SVR(
            kernel="rbf",
            C=self.c,
            epsilon=self.epsilon,
            gamma="scale",
            cache_size=self.cache_size_mb,
            max_iter=self.max_iter,
        )

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        del validation_features, validation_labels
        self._fit_scaled(train_features, train_labels, sample_weight=sample_weight)

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "SVR",
            "kernel": "rbf",
            "C": self.c,
            "epsilon": self.epsilon,
            "gamma": "scale",
            "cache_size_mb": self.cache_size_mb,
            "max_iter": self.max_iter,
            "fit_status": int(self.model.fit_status_),
            "n_support": int(self.model.support_.size),
            "scaler": "MaxAbsScaler",
        }


class PairMlpRegressor(Regressor):
    """Small frozen-feature MLP; sparse rows are densified per mini-batch."""

    def __init__(
        self,
        *,
        seed: int = 17,
        hidden_dim: int = 512,
        epochs: int = 30,
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        patience: int = 5,
        device: str | None = None,
        ligand_dim: int | None = None,
        interaction: str = "flat",
    ) -> None:
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ligand_dim = ligand_dim
        self.interaction = interaction
        self.model = None
        self.scaler = None
        self.best_epoch: int | None = None

    def _batch(self, features, indices: np.ndarray) -> np.ndarray:
        from scipy import sparse

        selected = features[indices]
        if self.scaler is not None:
            selected = self.scaler.transform(selected)
        if sparse.issparse(selected):
            selected = selected.toarray()
        return np.asarray(selected, dtype=np.float32)

    def _build(self, input_dim: int):
        torch.manual_seed(self.seed)
        if self.ligand_dim is not None:
            return _TwoTowerNetwork(
                input_dim,
                self.ligand_dim,
                self.hidden_dim,
                self.interaction,
            ).to(self.device)
        return torch.nn.Sequential(
            torch.nn.Linear(input_dim, self.hidden_dim),
            torch.nn.LayerNorm(self.hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden_dim // 2, 1),
        ).to(self.device)

    def fit(
        self,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        *,
        sample_weight=None,
    ) -> None:
        import torch
        from sklearn.preprocessing import MaxAbsScaler

        self.scaler = MaxAbsScaler().fit(train_features)
        self.model = self._build(int(train_features.shape[1]))
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        rng = np.random.default_rng(self.seed)
        best_loss = float("inf")
        best_state = None
        stale = 0

        labels = np.asarray(train_labels, dtype=np.float32)
        weights = (
            np.ones_like(labels)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float32)
        )
        for epoch in range(self.epochs):
            self.model.train()
            order = rng.permutation(len(labels))
            for start in range(0, len(order), self.batch_size):
                index = order[start : start + self.batch_size]
                x = torch.from_numpy(self._batch(train_features, index)).to(self.device)
                y = torch.from_numpy(labels[index]).to(self.device)
                w = torch.from_numpy(weights[index]).to(self.device)
                prediction = self.model(x).squeeze(-1)
                loss = (
                    torch.nn.functional.smooth_l1_loss(prediction, y, reduction="none") * w
                ).sum() / w.sum().clamp_min(1e-6)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            validation_prediction = self.predict(validation_features)
            validation_loss = float(np.mean(np.abs(validation_prediction - validation_labels)))
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                self.best_epoch = epoch + 1
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError("MLP training produced no checkpoint")
        self.model.load_state_dict(best_state)

    def predict(self, features) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("PairMlpRegressor.predict before fit")
        self.model.eval()
        output = np.empty(features.shape[0], dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, features.shape[0], self.batch_size):
                index = np.arange(start, min(start + self.batch_size, features.shape[0]))
                x = torch.from_numpy(self._batch(features, index)).to(self.device)
                output[index] = self.model(x).squeeze(-1).cpu().numpy()
        return output

    def describe(self) -> dict[str, Any]:
        return {
            "regressor": "frozen-feature-MLP",
            "seed": self.seed,
            "hidden_dim": self.hidden_dim,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "patience": self.patience,
            "best_epoch": self.best_epoch,
            "device": self.device,
            "architecture": (
                "flat" if self.ligand_dim is None else f"frozen-two-tower-{self.interaction}"
            ),
            "ligand_feature_count": self.ligand_dim,
        }
