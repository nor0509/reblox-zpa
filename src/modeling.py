"""Leakage-aware clustering, hypothesis analysis, and predictive models."""

from __future__ import annotations

import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
DEFAULT_INPUT = Path("data/processed/features_ml.parquet")
DEFAULT_OUTPUT_DIR = Path("reports/modeling")
HIT_QUANTILE = 0.90
RELEASE_COHORT_YEARS = 3
MIN_COHORT_SIZE = 20
PLATFORM_SHARE = 0.70

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

LIST_COLUMNS = ("genres_list", "categories_list")
PRICE_TIERS = ("Free", "<$10", "$10-$30", ">$30", "Unknown")
PRE_RELEASE_FLAGS = (
    "is_indie",
    "is_self_published",
    "is_early_access",
    "is_singleplayer",
    "is_multiplayer",
    "is_pure_singleplayer",
    "is_coop",
    "is_pvp",
    "has_controller_support",
    "has_steam_workshop",
    "is_vr_supported",
    "windows",
    "mac",
    "linux",
)
NUMERICAL_FEATURES = ("platforms_count", "required_age")
REQUIRED_COLUMNS = {
    "app_id",
    "split",
    "release_year",
    "reviews_per_day",
    "owners_min",
    "owners_max",
    "owners_midpoint",
    "game_age_days",
    "price_initial_usd",
    "price_tier",
    "genre_combo_yearly_supply",
    "wilson_score",
    "ccu_per_1k_reviews",
    *LIST_COLUMNS,
    *PRE_RELEASE_FLAGS,
    *NUMERICAL_FEATURES,
}


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return []


def release_cohort(release_year: pd.Series, width: int = RELEASE_COHORT_YEARS) -> pd.Series:
    """Map release years to fixed-width cohorts without using outcome data."""
    years = pd.to_numeric(release_year, errors="coerce")
    cohorts = np.floor(years / width) * width
    return pd.Series(cohorts, index=release_year.index).astype("Int64")


def fit_hit_thresholds(
    reference: pd.DataFrame,
    *,
    quantile: float = HIT_QUANTILE,
    min_cohort_size: int = MIN_COHORT_SIZE,
) -> tuple[dict[int, float], float]:
    """Fit relative-hit cutoffs from a reference partition only."""
    if not 0 < quantile < 1:
        raise ValueError("quantile musi należeć do przedziału (0, 1).")
    rates = pd.to_numeric(reference["reviews_per_day"], errors="coerce")
    valid = rates.notna() & np.isfinite(rates)
    if not valid.any():
        raise ValueError("Brak poprawnych wartości reviews_per_day do wyznaczenia progu hitu.")

    global_threshold = float(rates.loc[valid].quantile(quantile))
    cohorts = release_cohort(reference["release_year"])
    thresholds: dict[int, float] = {}
    grouped = pd.DataFrame({"cohort": cohorts, "rate": rates}).loc[valid].dropna(subset=["cohort"])
    for cohort, group in grouped.groupby("cohort"):
        if len(group) >= min_cohort_size:
            thresholds[int(cohort)] = float(group["rate"].quantile(quantile))
    return thresholds, global_threshold


def label_relative_hits(
    data: pd.DataFrame,
    thresholds: dict[int, float],
    global_threshold: float,
) -> pd.Series:
    """Apply train-fitted release-cohort thresholds to rows."""
    cohorts = release_cohort(data["release_year"])
    cutoffs = cohorts.map(thresholds).fillna(global_threshold)
    rates = pd.to_numeric(data["reviews_per_day"], errors="coerce")
    labels = rates.ge(cutoffs).where(rates.notna())
    return labels.astype("boolean")


def calculate_revenue_scenarios(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate revenue using SteamSpy owner bounds at initial list price."""
    price = pd.to_numeric(data["price_initial_usd"], errors="coerce").clip(lower=0)
    owners_min = pd.to_numeric(data["owners_min"], errors="coerce")
    owners_mid = pd.to_numeric(data["owners_midpoint"], errors="coerce")
    owners_max = pd.to_numeric(data["owners_max"], errors="coerce")
    age = pd.to_numeric(data["game_age_days"], errors="coerce").clip(lower=1)

    estimates = pd.DataFrame(index=data.index)
    estimates["revenue_low_list_price_usd"] = owners_min * price * PLATFORM_SHARE
    estimates["revenue_mid_list_price_usd"] = owners_mid * price * PLATFORM_SHARE
    estimates["revenue_high_list_price_usd"] = owners_max * price * PLATFORM_SHARE
    estimates["avg_daily_revenue_mid_list_price_usd"] = (
        estimates["revenue_mid_list_price_usd"] / age
    )
    return estimates


def _build_feature_encoder():
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

    class PreReleaseFeatureEncoder(TransformerMixin, BaseEstimator):
        def __init__(
            self,
            top_n: int = 10,
            include_price: bool = True,
            include_numerical: bool = True,
        ) -> None:
            self.top_n = top_n
            self.include_price = include_price
            self.include_numerical = include_numerical

        def fit(self, X: pd.DataFrame, y: Any = None) -> PreReleaseFeatureEncoder:
            if not isinstance(X, pd.DataFrame):
                raise TypeError("PreReleaseFeatureEncoder wymaga wejścia pandas.DataFrame.")
            if self.top_n < 1:
                raise ValueError("top_n musi być większe lub równe 1.")

            self.flag_columns_ = [column for column in PRE_RELEASE_FLAGS if column in X.columns]
            self.numeric_columns_ = (
                [column for column in NUMERICAL_FEATURES if column in X.columns]
                if self.include_numerical
                else []
            )
            self.mlb_ = {}
            self.top_labels_ = {}
            encoded_names: list[str] = []
            for column in LIST_COLUMNS:
                counts = Counter(
                    item
                    for values in X[column].map(_as_list)
                    for item in values
                    if item != "Other"
                )
                top_labels = [label for label, _ in counts.most_common(self.top_n)]
                classes = top_labels + ([] if "Other" in top_labels else ["Other"])
                encoder = MultiLabelBinarizer(classes=classes)
                encoder.fit([classes])
                self.top_labels_[column] = set(top_labels)
                self.mlb_[column] = encoder
                prefix = column.removesuffix("_list")
                encoded_names.extend(f"{prefix}_{label}" for label in encoder.classes_)

            self.scaler_ = StandardScaler()
            if self.numeric_columns_:
                numeric = X.loc[:, self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
                self.medians_ = numeric.median().fillna(0.0)
                self.scaler_.fit(numeric.fillna(self.medians_))
            else:
                self.medians_ = pd.Series(dtype=float)

            self.feature_names_out_ = np.asarray(
                encoded_names
                + self.flag_columns_
                + [f"{column}_scaled" for column in self.numeric_columns_]
                + (
                    [f"price_tier_{tier}" for tier in PRICE_TIERS]
                    if self.include_price
                    else []
                ),
                dtype=object,
            )
            return self

        def transform(self, X: pd.DataFrame) -> np.ndarray:
            if not isinstance(X, pd.DataFrame):
                raise TypeError("PreReleaseFeatureEncoder wymaga wejścia pandas.DataFrame.")
            parts: list[np.ndarray] = []
            for column in LIST_COLUMNS:
                top_labels = self.top_labels_[column]
                grouped = [
                    list(
                        dict.fromkeys(
                            item if item in top_labels else "Other"
                            for item in _as_list(values)
                        )
                    )
                    or ["Other"]
                    for values in X[column]
                ]
                parts.append(self.mlb_[column].transform(grouped).astype(np.float32))

            if self.flag_columns_:
                flags = X.loc[:, self.flag_columns_].copy()
                for column in self.flag_columns_:
                    flags[column] = flags[column].astype("boolean").fillna(False).astype(float)
                parts.append(flags.to_numpy(dtype=np.float32))

            if self.numeric_columns_:
                numeric = X.loc[:, self.numeric_columns_].apply(pd.to_numeric, errors="coerce")
                scaled = self.scaler_.transform(numeric.fillna(self.medians_))
                parts.append(scaled.astype(np.float32))

            if self.include_price:
                price_tier = X["price_tier"].fillna("Unknown").astype(str)
                parts.append(
                    np.column_stack(
                        [(price_tier == tier).to_numpy(dtype=np.float32) for tier in PRICE_TIERS]
                    )
                )
            return np.hstack(parts).astype(np.float32, copy=False)

        def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
            return self.feature_names_out_

    return PreReleaseFeatureEncoder


def _validate_input(data: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(f"Brak wymaganych kolumn w features_ml.parquet: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Plik features_ml.parquet nie zawiera rekordów.")
    if not {"train", "test"}.issubset(set(data["split"].dropna().astype(str))):
        raise ValueError("Kolumna split musi zawierać rekordy train i test.")
    if data["app_id"].duplicated().any():
        raise ValueError("Kolumna app_id musi jednoznacznie identyfikować rekordy.")


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> tuple[dict[str, float | None], list[list[int]]]:
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

    auc = (
        float(roc_auc_score(y_true, y_score))
        if np.unique(y_true).size == 2
        else None
    )
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {"auc_roc": auc, "f1": f1}, matrix


def _regression_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.expm1(y_true_log).clip(min=0)
    y_pred = np.expm1(y_pred_log).clip(min=0)
    return {
        "rmse_owner_rate_per_day": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae_owner_rate_per_day": float(mean_absolute_error(y_true, y_pred)),
        "r2_owner_rate_per_day": float(r2_score(y_true, y_pred)),
        "rmse_log_owner_rate": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "mae_log_owner_rate": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log_owner_rate": float(r2_score(y_true_log, y_pred_log)),
    }


def _record_metrics(
    records: list[dict[str, Any]],
    *,
    task: str,
    model: str,
    evaluation: str,
    fold: int | None,
    metrics: dict[str, float | None],
    trial: int | None = None,
) -> None:
    for metric, value in metrics.items():
        records.append(
            {
                "task": task,
                "model": model,
                "evaluation": evaluation,
                "fold": fold,
                "trial": trial,
                "metric": metric,
                "value": value,
            }
        )


def _summarize_cv_folds(
    fold_metrics: list[dict[str, float | None]],
) -> dict[str, float | None]:
    if not fold_metrics:
        raise ValueError("Walidacja krzyżowa nie zwróciła wyników.")

    summary: dict[str, float | None] = {}
    metric_names = [name for name in fold_metrics[0] if name != "fold"]
    for metric in metric_names:
        values = [fold[metric] for fold in fold_metrics if fold.get(metric) is not None]
        summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
        summary[f"{metric}_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else None
        )
    return summary


def _suggest_lightgbm_params(trial: Any) -> dict[str, int | float]:
    max_depth = trial.suggest_int("max_depth", 3, 10)
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, min(63, 2**max_depth)),
        "max_depth": max_depth,
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _record_tuning_trials(
    records: list[dict[str, Any]],
    *,
    model: str,
    trial_results: dict[int, dict[str, Any]],
) -> None:
    for trial_number, result in sorted(trial_results.items()):
        metrics = dict(result["metrics"])
        metrics.update(
            {f"param_{name}": float(value) for name, value in result["params"].items()}
        )
        _record_metrics(
            records,
            task="hyperparameter_tuning",
            model=model,
            evaluation="trial",
            fold=None,
            metrics=metrics,
            trial=trial_number + 1,
        )


def _tune_lightgbm_classifier(
    X: pd.DataFrame,
    rates: pd.Series,
    years: pd.Series,
    *,
    top_n: int,
    random_state: int,
    n_trials: int,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], int]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_results: dict[int, dict[str, Any]] = {}

    def objective(trial: Any) -> float:
        params = _suggest_lightgbm_params(trial)
        folds = _cross_validate_classifier(
            X,
            rates,
            years,
            top_n=top_n,
            random_state=random_state,
            model_params=params,
        )
        summary = _summarize_cv_folds(folds)
        score = summary["auc_roc_mean"]
        if score is None:
            raise ValueError("Nie można obliczyć AUC dla wyników CV klasyfikatora.")
        trial_results[trial.number] = {"params": params, "metrics": summary}
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, trial_results, study.best_trial.number


def _tune_lightgbm_regressor(
    X: pd.DataFrame,
    target_log: np.ndarray,
    *,
    top_n: int,
    random_state: int,
    n_trials: int,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], int]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_results: dict[int, dict[str, Any]] = {}

    def objective(trial: Any) -> float:
        params = _suggest_lightgbm_params(trial)
        folds = _cross_validate_regressor(
            X,
            target_log,
            top_n=top_n,
            random_state=random_state,
            model_params=params,
        )
        summary = _summarize_cv_folds(folds)
        score = summary["rmse_log_owner_rate_mean"]
        if score is None:
            raise ValueError("Nie można obliczyć RMSE log dla wyników CV regresora.")
        trial_results[trial.number] = {"params": params, "metrics": summary}
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, trial_results, study.best_trial.number


def _cross_validate_classifier(
    X: pd.DataFrame,
    rates: pd.Series,
    years: pd.Series,
    *,
    top_n: int,
    random_state: int,
    model_params: dict[str, Any] | None = None,
) -> list[dict[str, float | None]]:
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import KFold

    Encoder = _build_feature_encoder()
    splitter = KFold(n_splits=5, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float | None]] = []

    for fold, (train_idx, validation_idx) in enumerate(splitter.split(X), start=1):
        fold_train = X.iloc[train_idx]
        fold_validation = X.iloc[validation_idx]
        thresholds, global_threshold = fit_hit_thresholds(
            pd.DataFrame(
                {
                    "release_year": years.iloc[train_idx],
                    "reviews_per_day": rates.iloc[train_idx],
                },
                index=fold_train.index,
            )
        )
        y_train = label_relative_hits(
            pd.DataFrame(
                {"release_year": years.iloc[train_idx], "reviews_per_day": rates.iloc[train_idx]},
                index=fold_train.index,
            ),
            thresholds,
            global_threshold,
        ).astype(int).to_numpy()
        y_validation = label_relative_hits(
            pd.DataFrame(
                {
                    "release_year": years.iloc[validation_idx],
                    "reviews_per_day": rates.iloc[validation_idx],
                },
                index=fold_validation.index,
            ),
            thresholds,
            global_threshold,
        ).astype(int).to_numpy()
        if np.unique(y_train).size < 2:
            raise ValueError(f"Fold {fold}: klasyfikacja wymaga obu klas w części treningowej.")

        encoder = Encoder(top_n=top_n, include_price=True, include_numerical=True)
        train_matrix = encoder.fit_transform(fold_train)
        validation_matrix = encoder.transform(fold_validation)
        positives = int(y_train.sum())
        negatives = int(len(y_train) - positives)
        params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 1.0,
            "subsample_freq": 1,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "scale_pos_weight": negatives / max(positives, 1),
            "random_state": random_state,
            "n_jobs": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        params.update(model_params or {})
        model = LGBMClassifier(**params)
        model.fit(train_matrix, y_train)
        scores = model.predict_proba(validation_matrix)[:, 1]
        metrics, _ = _classification_metrics(
            y_validation,
            (scores >= 0.5).astype(int),
            scores,
        )
        metrics["fold"] = float(fold)
        fold_metrics.append(metrics)

    return fold_metrics


def _cross_validate_regressor(
    X: pd.DataFrame,
    target_log: np.ndarray,
    *,
    top_n: int,
    random_state: int,
    model_params: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import KFold

    Encoder = _build_feature_encoder()
    splitter = KFold(n_splits=5, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float]] = []

    for fold, (train_idx, validation_idx) in enumerate(splitter.split(X), start=1):
        encoder = Encoder(top_n=top_n, include_price=True, include_numerical=True)
        train_matrix = encoder.fit_transform(X.iloc[train_idx])
        validation_matrix = encoder.transform(X.iloc[validation_idx])
        params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 1.0,
            "subsample_freq": 1,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 0.0,
            "random_state": random_state,
            "n_jobs": 1,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        params.update(model_params or {})
        model = LGBMRegressor(**params)
        model.fit(train_matrix, target_log[train_idx])
        prediction = model.predict(validation_matrix)
        metrics: dict[str, float] = _regression_metrics(
            target_log[validation_idx],
            prediction,
        )
        metrics["fold"] = float(fold)
        fold_metrics.append(metrics)
    return fold_metrics


def _cluster_metrics(
    embedding: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float | int | None]:
    from sklearn.metrics import davies_bouldin_score, silhouette_score

    non_noise = labels != -1
    cluster_count = int(np.unique(labels[non_noise]).size)
    valid_count = int(non_noise.sum())
    silhouette = None
    davies_bouldin = None
    if cluster_count >= 2 and valid_count > cluster_count:
        silhouette = float(silhouette_score(embedding[non_noise], labels[non_noise]))
        davies_bouldin = float(davies_bouldin_score(embedding[non_noise], labels[non_noise]))
    return {
        "cluster_count_excluding_noise": cluster_count,
        "noise_count": int((labels == -1).sum()),
        "noise_fraction": float(np.mean(labels == -1)),
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
    }


def _spearman_profile(frame: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    from scipy.stats import spearmanr

    results: dict[str, dict[str, float | int | None]] = {}
    supply = pd.to_numeric(frame["genre_combo_yearly_supply"], errors="coerce")
    for outcome in ("wilson_score", "reviews_per_day", "ccu_per_1k_reviews"):
        values = pd.to_numeric(frame[outcome], errors="coerce")
        valid = supply.notna() & values.notna() & np.isfinite(supply) & np.isfinite(values)
        if valid.sum() < 3 or supply.loc[valid].nunique() < 2 or values.loc[valid].nunique() < 2:
            results[outcome] = {"n": int(valid.sum()), "spearman_rho": None, "p_value": None}
            continue
        correlation = spearmanr(supply.loc[valid], values.loc[valid])
        results[outcome] = {
            "n": int(valid.sum()),
            "spearman_rho": float(correlation.statistic),
            "p_value": float(correlation.pvalue),
        }
    return results


def _group_hit_rates(
    frame: pd.DataFrame,
    hit_labels: pd.Series,
) -> list[dict[str, Any]]:
    indie = frame["is_indie"].fillna(False).astype(bool)
    coop = frame["is_coop"].fillna(False).astype(bool)
    workshop = frame["has_steam_workshop"].fillna(False).astype(bool)
    pure_singleplayer = frame["is_pure_singleplayer"].fillna(False).astype(bool)
    groups = {
        "is_indie": indie,
        "is_coop": coop,
        "has_steam_workshop": workshop,
        "is_pure_singleplayer": pure_singleplayer,
        "indie_and_coop_or_workshop": indie & (coop | workshop),
        "indie_pure_singleplayer": indie & pure_singleplayer,
        "standard_pure_singleplayer": (
            pure_singleplayer & ~indie & ~coop & ~workshop
        ),
    }
    comparisons: list[dict[str, Any]] = []
    for group_name, mask in groups.items():
        labels = hit_labels.loc[frame.index[mask]].dropna().astype(bool)
        if labels.empty:
            continue
        comparisons.append(
            {
                "group": group_name,
                "games": len(labels),
                "hit_games": int(labels.sum()),
                "relative_hit_rate": float(labels.mean()),
            }
        )
    return comparisons


def _price_tier_profile(
    frame: pd.DataFrame,
    revenue_estimates: pd.DataFrame,
) -> list[dict[str, Any]]:
    profile = frame[["price_tier", "reviews_per_day", "wilson_score", "ccu_per_1k_reviews"]].copy()
    profile = profile.join(revenue_estimates)
    grouped = profile.groupby("price_tier", dropna=False)
    result: list[dict[str, Any]] = []
    for tier, group in grouped:
        result.append(
            {
                "price_tier": str(tier),
                "games": len(group),
                "median_reviews_per_day": float(group["reviews_per_day"].median()),
                "median_wilson_score": float(group["wilson_score"].median()),
                "median_ccu_per_1k_reviews": float(group["ccu_per_1k_reviews"].median()),
                "median_avg_daily_revenue_mid_list_price_usd": float(
                    group["avg_daily_revenue_mid_list_price_usd"].median()
                ),
            }
        )
    return result


def _shap_importance(
    model: Any,
    feature_names: np.ndarray,
    matrix: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    import shap

    sample_size = min(1000, len(matrix))
    rng = np.random.default_rng(RANDOM_STATE)
    indices = np.sort(rng.choice(len(matrix), size=sample_size, replace=False))
    sampled = matrix[indices]
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sampled)
    if isinstance(values, list):
        values = values[-1]
    shap_matrix = np.asarray(values)
    if shap_matrix.ndim == 3:
        shap_matrix = shap_matrix[:, :, -1]
    if shap_matrix.shape != (sample_size, len(feature_names)):
        raise ValueError(f"Nieoczekiwany kształt SHAP dla modelu {model_name}: {shap_matrix.shape}.")

    return pd.DataFrame(
        {
            "feature": feature_names,
            "mean_absolute_shap": np.abs(shap_matrix).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)


def run_modeling(
    input_path: Path | str = DEFAULT_INPUT,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    top_n: int = 10,
    min_cluster_size: int = 50,
    tuning_trials: int = 20,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run clustering, anomaly detection, hypothesis profiles, and predictive models."""
    if top_n < 1:
        raise ValueError("top_n musi być większe lub równe 1.")
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size musi być większe lub równe 2.")
    if tuning_trials < 1:
        raise ValueError("tuning_trials musi być większe lub równe 1.")
    source = Path(input_path)
    destination = Path(output_dir)
    if not source.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {source}")
    destination.mkdir(parents=True, exist_ok=True)

    data = pd.read_parquet(source).reset_index(drop=True)
    _validate_input(data)
    train = data.loc[data["split"].astype(str).eq("train")].copy()
    test = data.loc[data["split"].astype(str).eq("test")].copy()
    if len(train) < max(25, min_cluster_size + 1) or len(test) < 2:
        raise ValueError("Za mało rekordów train/test do uruchomienia walidacji i clusteringu.")
    revenue_estimates = calculate_revenue_scenarios(data)

    encoder_type = _build_feature_encoder()
    cluster_encoder = encoder_type(
        top_n=top_n,
        include_price=False,
        include_numerical=False,
    )
    train_cluster_matrix = cluster_encoder.fit_transform(train)
    test_cluster_matrix = cluster_encoder.transform(test)

    import hdbscan
    import umap
    from hdbscan import approximate_predict

    if len(train) < 3:
        raise ValueError("UMAP wymaga co najmniej trzech rekordów treningowych.")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, len(train) - 1),
        min_dist=0.1,
        metric="cosine",
        random_state=random_state,
        transform_seed=random_state,
        n_jobs=1,
        compatibility_layout=False,
    )
    train_embedding = reducer.fit_transform(train_cluster_matrix)
    test_embedding = reducer.transform(test_cluster_matrix)
    if not np.isfinite(train_embedding).all():
        raise ValueError("UMAP zwrócił nieprawidłowe współrzędne dla danych train.")
    if min_cluster_size > len(train):
        raise ValueError("min_cluster_size nie może przekraczać liczby rekordów train.")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        prediction_data=True,
        core_dist_n_jobs=1,
    )
    train_clusters = clusterer.fit_predict(train_embedding)
    valid_test_embedding = np.isfinite(test_embedding).all(axis=1)
    test_clusters = np.full(len(test), -1, dtype=int)
    test_strengths = np.zeros(len(test), dtype=float)
    if valid_test_embedding.any():
        predicted_clusters, predicted_strengths = approximate_predict(
            clusterer,
            test_embedding[valid_test_embedding],
        )
        test_clusters[valid_test_embedding] = predicted_clusters
        test_strengths[valid_test_embedding] = predicted_strengths
    invalid_test_embedding_count = int((~valid_test_embedding).sum())
    if invalid_test_embedding_count:
        logger.warning(
            "UMAP zwrócił nieprawidłowe współrzędne dla %d rekordów testowych; "
            "oznaczono je jako szum HDBSCAN.",
            invalid_test_embedding_count,
        )

    cluster_metrics = _cluster_metrics(train_embedding, train_clusters)
    cluster_labels = pd.Series(index=data.index, dtype="int64")
    cluster_labels.loc[train.index] = train_clusters
    cluster_labels.loc[test.index] = test_clusters
    cluster_data = data.copy()
    cluster_data["_cluster"] = cluster_labels
    cluster_data = cluster_data.join(revenue_estimates)
    cluster_profiles = (
        cluster_data.groupby("_cluster", dropna=False)
        .agg(
            games=("app_id", "size"),
            mean_yearly_supply=("genre_combo_yearly_supply", "mean"),
            median_wilson_score=("wilson_score", "median"),
            median_reviews_per_day=("reviews_per_day", "median"),
            median_ccu_per_1k_reviews=("ccu_per_1k_reviews", "median"),
            median_price_initial_usd=("price_initial_usd", "median"),
            median_estimated_lifetime_revenue_usd=("revenue_mid_list_price_usd", "median"),
            sum_estimated_lifetime_revenue_usd=("revenue_mid_list_price_usd", "sum"),
        )
        .reset_index()
        .rename(columns={"_cluster": "cluster"})
    )
    composition = []
    for cluster, group in cluster_data.groupby("_cluster", dropna=False):
        genres = Counter(label for values in group["genres_list"] for label in _as_list(values))
        categories = Counter(
            label for values in group["categories_list"] for label in _as_list(values)
        )
        composition.append(
            {
                "cluster": cluster,
                "top_genres": ", ".join(label for label, _ in genres.most_common(3)),
                "top_categories": ", ".join(
                    label for label, _ in categories.most_common(3)
                ),
                "indie_share": float(group["is_indie"].mean()),
                "coop_share": float(group["is_coop"].mean()),
                "workshop_share": float(group["has_steam_workshop"].mean()),
                "pure_singleplayer_share": float(group["is_pure_singleplayer"].mean()),
            }
        )
    cluster_profiles = cluster_profiles.merge(
        pd.DataFrame(composition),
        on="cluster",
        how="left",
        validate="one_to_one",
    )
    cluster_profiles.to_csv(destination / "cluster_profiles.csv", index=False)

    hit_thresholds, global_hit_threshold = fit_hit_thresholds(train)
    hit_train = label_relative_hits(train, hit_thresholds, global_hit_threshold)
    hit_test = label_relative_hits(test, hit_thresholds, global_hit_threshold)
    train_valid = hit_train.notna()
    test_valid = hit_test.notna()
    if hit_train.loc[train_valid].nunique() < 2:
        raise ValueError("Etykieta relative_hit ma tylko jedną klasę w train.")
    if hit_test.loc[test_valid].nunique() < 2:
        raise ValueError("Etykieta relative_hit ma tylko jedną klasę w test; ROC-AUC nie będzie możliwe.")

    x_train = train.loc[train_valid]
    x_test = test.loc[test_valid]
    y_train = hit_train.loc[train_valid].astype(int).to_numpy()
    y_test = hit_test.loc[test_valid].astype(int).to_numpy()
    rate_train = pd.to_numeric(x_train["reviews_per_day"], errors="coerce")
    year_train = x_train["release_year"]

    from lightgbm import LGBMClassifier, LGBMRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    metrics_rows: list[dict[str, Any]] = []
    _record_metrics(
        metrics_rows,
        task="clustering",
        model="umap_hdbscan",
        evaluation="train",
        fold=None,
        metrics={
            "cluster_count_excluding_noise": float(
                cluster_metrics["cluster_count_excluding_noise"]
            ),
            "noise_count": float(cluster_metrics["noise_count"]),
            "silhouette": cluster_metrics["silhouette"],
            "davies_bouldin": cluster_metrics["davies_bouldin"],
            "noise_fraction": float(cluster_metrics["noise_fraction"]),
        },
    )
    _record_metrics(
        metrics_rows,
        task="run_configuration",
        model="pipeline",
        evaluation="config",
        fold=None,
        metrics={
            "random_state": float(random_state),
            "top_n_categories": float(top_n),
            "min_cluster_size": float(min_cluster_size),
            "tuning_trials_per_model": float(tuning_trials),
        },
    )

    logistic_encoder = encoder_type(top_n=top_n, include_price=True, include_numerical=True)
    logistic_train = logistic_encoder.fit_transform(x_train)
    logistic_test = logistic_encoder.transform(x_test)
    logistic = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    logistic.fit(logistic_train, y_train)
    logistic_scores = logistic.predict_proba(logistic_test)[:, 1]
    logistic_pred = (logistic_scores >= 0.5).astype(int)
    logistic_metrics, logistic_cm = _classification_metrics(y_test, logistic_pred, logistic_scores)
    _record_metrics(
        metrics_rows,
        task="classification_relative_hit",
        model="logistic_regression",
        evaluation="test",
        fold=None,
        metrics=logistic_metrics,
    )
    _record_metrics(
        metrics_rows,
        task="classification_relative_hit",
        model="logistic_regression",
        evaluation="test",
        fold=None,
        metrics={
            "confusion_tn": float(logistic_cm[0][0]),
            "confusion_fp": float(logistic_cm[0][1]),
            "confusion_fn": float(logistic_cm[1][0]),
            "confusion_tp": float(logistic_cm[1][1]),
        },
    )
    classifier_params, classifier_trials, classifier_best_trial = _tune_lightgbm_classifier(
        x_train,
        rate_train,
        year_train,
        top_n=top_n,
        random_state=random_state,
        n_trials=tuning_trials,
    )
    _record_tuning_trials(
        metrics_rows,
        model="lightgbm_classifier",
        trial_results=classifier_trials,
    )
    _record_metrics(
        metrics_rows,
        task="hyperparameter_tuning",
        model="lightgbm_classifier",
        evaluation="best",
        fold=None,
        metrics={
            "best_trial_number": float(classifier_best_trial + 1),
            "cv_auc_roc_mean": float(
                classifier_trials[classifier_best_trial]["metrics"]["auc_roc_mean"]
            ),
            **{f"param_{name}": float(value) for name, value in classifier_params.items()},
        },
    )
    classifier_cv_summary = classifier_trials[classifier_best_trial]["metrics"]
    for metric in ("auc_roc", "f1"):
        _record_metrics(
            metrics_rows,
            task="classification_relative_hit",
            model="lightgbm",
            evaluation="cross_validation_summary",
            fold=None,
            metrics={
                f"{metric}_mean": classifier_cv_summary[f"{metric}_mean"],
                f"{metric}_std": classifier_cv_summary[f"{metric}_std"],
            },
        )

    lgbm_classifier_encoder = encoder_type(
        top_n=top_n,
        include_price=True,
        include_numerical=True,
    )
    lgbm_classifier_train = lgbm_classifier_encoder.fit_transform(x_train)
    lgbm_classifier_test = lgbm_classifier_encoder.transform(x_test)
    positives = int(y_train.sum())
    negatives = len(y_train) - positives
    lgbm_classifier = LGBMClassifier(
        **classifier_params,
        scale_pos_weight=negatives / max(positives, 1),
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        subsample_freq=1,
    )
    lgbm_classifier.fit(lgbm_classifier_train, y_train)
    lgbm_classifier_scores = lgbm_classifier.predict_proba(lgbm_classifier_test)[:, 1]
    lgbm_classifier_pred = (lgbm_classifier_scores >= 0.5).astype(int)
    lgbm_classifier_metrics, lgbm_classifier_cm = _classification_metrics(
        y_test,
        lgbm_classifier_pred,
        lgbm_classifier_scores,
    )
    _record_metrics(
        metrics_rows,
        task="classification_relative_hit",
        model="lightgbm",
        evaluation="test",
        fold=None,
        metrics=lgbm_classifier_metrics,
    )
    _record_metrics(
        metrics_rows,
        task="classification_relative_hit",
        model="lightgbm",
        evaluation="test",
        fold=None,
        metrics={
            "confusion_tn": float(lgbm_classifier_cm[0][0]),
            "confusion_fp": float(lgbm_classifier_cm[0][1]),
            "confusion_fn": float(lgbm_classifier_cm[1][0]),
            "confusion_tp": float(lgbm_classifier_cm[1][1]),
        },
    )
    owner_rate = (
        pd.to_numeric(data["owners_midpoint"], errors="coerce")
        / pd.to_numeric(data["game_age_days"], errors="coerce").clip(lower=1)
    )
    target_log_owner_rate = np.log1p(owner_rate.clip(lower=0))
    regression_train_mask = data["split"].astype(str).eq("train") & target_log_owner_rate.notna()
    regression_test_mask = data["split"].astype(str).eq("test") & target_log_owner_rate.notna()
    regression_train = data.loc[regression_train_mask]
    regression_test = data.loc[regression_test_mask]
    regression_y_train = target_log_owner_rate.loc[regression_train_mask].to_numpy()
    regression_y_test = target_log_owner_rate.loc[regression_test_mask].to_numpy()

    linear_encoder = encoder_type(top_n=top_n, include_price=True, include_numerical=True)
    linear_train = linear_encoder.fit_transform(regression_train)
    linear_test = linear_encoder.transform(regression_test)
    linear = LinearRegression()
    linear.fit(linear_train, regression_y_train)
    linear_prediction = linear.predict(linear_test)
    linear_metrics = _regression_metrics(regression_y_test, linear_prediction)
    _record_metrics(
        metrics_rows,
        task="regression_owner_acquisition_rate",
        model="linear_regression",
        evaluation="test",
        fold=None,
        metrics=linear_metrics,
    )
    regressor_params, regressor_trials, regressor_best_trial = _tune_lightgbm_regressor(
        regression_train,
        regression_y_train,
        top_n=top_n,
        random_state=random_state,
        n_trials=tuning_trials,
    )
    _record_tuning_trials(
        metrics_rows,
        model="lightgbm_regressor",
        trial_results=regressor_trials,
    )
    _record_metrics(
        metrics_rows,
        task="hyperparameter_tuning",
        model="lightgbm_regressor",
        evaluation="best",
        fold=None,
        metrics={
            "best_trial_number": float(regressor_best_trial + 1),
            "cv_rmse_log_owner_rate_mean": float(
                regressor_trials[regressor_best_trial]["metrics"][
                    "rmse_log_owner_rate_mean"
                ]
            ),
            **{f"param_{name}": float(value) for name, value in regressor_params.items()},
        },
    )
    regression_cv_summary = regressor_trials[regressor_best_trial]["metrics"]
    for metric in (
        "rmse_owner_rate_per_day",
        "mae_owner_rate_per_day",
        "r2_owner_rate_per_day",
        "rmse_log_owner_rate",
        "mae_log_owner_rate",
        "r2_log_owner_rate",
    ):
        _record_metrics(
            metrics_rows,
            task="regression_owner_acquisition_rate",
            model="lightgbm",
            evaluation="cross_validation_summary",
            fold=None,
            metrics={
                f"{metric}_mean": regression_cv_summary[f"{metric}_mean"],
                f"{metric}_std": regression_cv_summary[f"{metric}_std"],
            },
        )

    lgbm_regressor_encoder = encoder_type(
        top_n=top_n,
        include_price=True,
        include_numerical=True,
    )
    lgbm_regressor_train = lgbm_regressor_encoder.fit_transform(regression_train)
    lgbm_regressor_test = lgbm_regressor_encoder.transform(regression_test)
    lgbm_regressor = LGBMRegressor(
        **regressor_params,
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        subsample_freq=1,
    )
    lgbm_regressor.fit(lgbm_regressor_train, regression_y_train)
    lgbm_regressor_prediction = lgbm_regressor.predict(lgbm_regressor_test)
    lgbm_regressor_metrics = _regression_metrics(
        regression_y_test,
        lgbm_regressor_prediction,
    )
    _record_metrics(
        metrics_rows,
        task="regression_owner_acquisition_rate",
        model="lightgbm",
        evaluation="test",
        fold=None,
        metrics=lgbm_regressor_metrics,
    )
    shap_importance = {
        "lightgbm_classifier": _shap_importance(
            lgbm_classifier,
            lgbm_classifier_encoder.get_feature_names_out(),
            lgbm_classifier_test,
            "classification",
        ),
        "lightgbm_regressor": _shap_importance(
            lgbm_regressor,
            lgbm_regressor_encoder.get_feature_names_out(),
            lgbm_regressor_test,
            "regression",
        ),
    }
    for model_name, importance in shap_importance.items():
        for row in importance.head(10).itertuples(index=False):
            _record_metrics(
                metrics_rows,
                task="shap_importance",
                model=model_name,
                evaluation="test_sample",
                fold=None,
                metrics={f"mean_abs_shap::{row.feature}": float(row.mean_absolute_shap)},
            )

    from sklearn.ensemble import IsolationForest

    anomaly_features = ("wilson_score", "ccu_per_1k_reviews")
    anomaly_train = train.loc[:, anomaly_features].apply(pd.to_numeric, errors="coerce")
    anomaly_test = test.loc[:, anomaly_features].apply(pd.to_numeric, errors="coerce")
    anomaly_medians = anomaly_train.median().fillna(0.0)
    anomaly_train = anomaly_train.fillna(anomaly_medians)
    anomaly_test = anomaly_test.fillna(anomaly_medians)
    anomaly_model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=1,
    )
    anomaly_model.fit(anomaly_train)
    anomaly_labels = anomaly_model.predict(anomaly_test)
    anomaly_scores = anomaly_model.decision_function(anomaly_test)
    anomaly_mask = anomaly_labels == -1
    anomaly_columns = [
        "app_id",
        "name",
        "release_date",
        "genres_str",
        "categories_str",
        "wilson_score",
        "ccu_per_1k_reviews",
        "total_reviews",
        "ccu",
        "price_initial_usd",
        "is_indie",
        "is_coop",
        "has_steam_workshop",
    ]
    anomaly_output = test.loc[:, [column for column in anomaly_columns if column in test]].copy()
    anomaly_output["anomaly_score"] = anomaly_scores
    anomaly_output = anomaly_output.loc[anomaly_mask].sort_values("anomaly_score")
    anomaly_output.to_csv(
        destination / "anomaly_games.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _record_metrics(
        metrics_rows,
        task="anomaly_detection",
        model="isolation_forest",
        evaluation="test",
        fold=None,
        metrics={
            "anomaly_fraction": float(np.mean(anomaly_mask)),
            "anomaly_count": float(anomaly_mask.sum()),
        },
    )

    test_with_hits = test.copy()
    test_hits = hit_test.loc[test.index]
    for outcome, profile in _spearman_profile(test_with_hits).items():
        _record_metrics(
            metrics_rows,
            task="hypothesis_supply_vs_demand",
            model=outcome,
            evaluation="test",
            fold=None,
            metrics={
                "n": float(profile["n"]),
                "spearman_rho": profile["spearman_rho"],
                "p_value": profile["p_value"],
            },
        )
    for profile in _group_hit_rates(test_with_hits, test_hits):
        _record_metrics(
            metrics_rows,
            task="hypothesis_relative_hit_rate",
            model=str(profile["group"]),
            evaluation="test",
            fold=None,
            metrics={
                "games": float(profile["games"]),
                "hit_games": float(profile["hit_games"]),
                "relative_hit_rate": float(profile["relative_hit_rate"]),
            },
        )
    for profile in _price_tier_profile(
        test_with_hits,
        revenue_estimates.loc[test.index],
    ):
        _record_metrics(
            metrics_rows,
            task="hypothesis_price_tier",
            model=str(profile["price_tier"]),
            evaluation="test",
            fold=None,
            metrics={
                key: float(value)
                for key, value in profile.items()
                if key != "price_tier"
            },
        )

    pd.DataFrame(metrics_rows).to_csv(destination / "model_summary.csv", index=False)
    logger.info(
        "Modelowanie zakończone. Raporty zapisano w %s (train=%d, test=%d).",
        destination,
        len(train),
        len(test),
    )
    return {
        "rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "clusters": cluster_metrics["cluster_count_excluding_noise"],
        "metrics_file": str(destination / "model_summary.csv"),
        "anomaly_file": str(destination / "anomaly_games.csv"),
    }
