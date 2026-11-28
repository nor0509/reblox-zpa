"""Leakage-safe feature engineering for the machine-learning dataset."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
DEFAULT_INPUT = Path("data/processed/games_silver.parquet")
DEFAULT_OUTPUT = Path("data/processed/features_ml.parquet")
NUMERICAL_FEATURES = ("log_price_usd", "platforms_count", "game_age_days")
LIST_FEATURES = ("genres_list", "categories_list")


def _normalise_list(value: object) -> list[str]:
    """Return a clean list for a Parquet list column."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, Iterable):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _stratification_labels(data: pd.DataFrame) -> pd.Series:
    """Choose a stable stratification label, grouping rare genres when needed."""
    target = data["target_is_evergreen"].astype("boolean").fillna(False).astype(str)
    if target.nunique() == 2 and target.value_counts().min() >= 2:
        return target

    genre = data["primary_genre"].fillna("Unknown").astype(str)
    counts = genre.value_counts()
    labels = genre.where(genre.map(counts) >= 2, "Other")
    if labels.nunique() > 1 and labels.value_counts().min() >= 2:
        return labels
    return pd.Series("all", index=data.index)


def _fit_top_labels(train: pd.DataFrame, column: str, top_n: int) -> list[str]:
    values = train[column].map(_normalise_list)
    counts = pd.Series(item for items in values for item in items).value_counts()
    return counts.head(top_n).index.tolist()


def _binarize(
    train: pd.DataFrame, test: pd.DataFrame, column: str, top_n: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    top_labels = _fit_top_labels(train, column, top_n)

    def grouped(frame: pd.DataFrame) -> list[list[str]]:
        return [
            [item if item in top_labels else "Other" for item in _normalise_list(value)]
            or ["Other"]
            for value in frame[column]
        ]

    train_values = grouped(train)
    test_values = grouped(test)
    encoder = MultiLabelBinarizer()
    train_encoded = encoder.fit_transform(train_values)
    test_encoded = encoder.transform(test_values)
    prefix = column.removesuffix("_list")
    encoded_columns = [f"{prefix}_{label}" for label in encoder.classes_]
    train[encoded_columns] = train_encoded
    test[encoded_columns] = test_encoded
    return train, test


def _add_yearly_supply(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    def combo(frame: pd.DataFrame) -> pd.Series:
        return frame["genres_list"].map(
            lambda value: "|".join(sorted(_normalise_list(value))) or "Unknown"
        )

    train["_genre_combo"] = combo(train)
    test["_genre_combo"] = combo(test)
    yearly_counts = (
        train.groupby(["_genre_combo", "release_year"], dropna=False)
        .size()
        .rename("annual_releases")
        .reset_index()
    )
    supply = yearly_counts.groupby("_genre_combo")["annual_releases"].mean()
    default_supply = float(yearly_counts["annual_releases"].mean()) if not yearly_counts.empty else 0.0
    train["genre_combo_yearly_supply"] = train["_genre_combo"].map(supply).fillna(default_supply)
    test["genre_combo_yearly_supply"] = test["_genre_combo"].map(supply).fillna(default_supply)
    train.drop(columns="_genre_combo", inplace=True)
    test.drop(columns="_genre_combo", inplace=True)
    return train, test


def _scale_numericals(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    medians = train.loc[:, NUMERICAL_FEATURES].apply(pd.to_numeric, errors="coerce").median()
    train_values = train.loc[:, NUMERICAL_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(medians)
    test_values = test.loc[:, NUMERICAL_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(medians)
    scaler = StandardScaler()
    train.loc[:, [f"{column}_scaled" for column in NUMERICAL_FEATURES]] = scaler.fit_transform(
        train_values
    )
    test.loc[:, [f"{column}_scaled" for column in NUMERICAL_FEATURES]] = scaler.transform(
        test_values
    )
    return train, test


def build_features(
    input_path: Path | str = DEFAULT_INPUT,
    output_path: Path | str = DEFAULT_OUTPUT,
    *,
    top_n: int = 10,
    test_size: float = 0.2,
) -> dict[str, int]:
    """Build and persist the leakage-safe ML feature dataset."""
    if top_n < 1:
        raise ValueError("top_n musi być większe lub równe 1.")
    source = Path(input_path)
    destination = Path(output_path)
    if not source.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {source}")

    data = pd.read_parquet(source)
    if data.empty:
        raise ValueError("Plik wejściowy nie zawiera rekordów.")
    required = {
        "is_delisted_or_bundled",
        "ccu",
        "estimated_revenue_usd",
        "price_initial_usd",
        "is_singleplayer",
        "is_multiplayer",
        "genres_list",
        "categories_list",
        "primary_genre",
        "target_is_evergreen",
        "release_year",
        *NUMERICAL_FEATURES,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Brak wymaganych kolumn: {', '.join(missing)}")

    data = data.loc[data["is_delisted_or_bundled"].eq(False)].copy()
    if len(data) < 2:
        raise ValueError("Po odfiltrowaniu delisted/bundled pozostał mniej niż jeden rekord.")
    price = pd.to_numeric(data["price_initial_usd"], errors="coerce")
    data["price_tier"] = np.select(
        [
            price.eq(0),
            price.gt(0) & price.lt(10),
            price.ge(10) & price.le(30),
            price.gt(30),
        ],
        ["Free", "<$10", "$10-$30", ">$30"],
        default="Unknown",
    )
    data["is_pure_singleplayer"] = (
        data["is_singleplayer"].fillna(False).astype(bool)
        & ~data["is_multiplayer"].fillna(False).astype(bool)
    )

    stratify = _stratification_labels(data)
    train, test = train_test_split(
        data,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify if stratify.nunique() > 1 else None,
    )
    train = train.copy()
    test = test.copy()
    train, test = _add_yearly_supply(train, test)
    for column in LIST_FEATURES:
        train, test = _binarize(train, test, column, top_n)
    train, test = _scale_numericals(train, test)
    train["split"] = "train"
    test["split"] = "test"
    result = pd.concat([train, test], axis=0).sort_index()
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(destination, index=False)
    logger.info(
        "ML preprocessing zakończony: %d wierszy (%d train, %d test), %d kolumn zapisano do %s.",
        len(result),
        len(train),
        len(test),
        len(result.columns),
        destination,
    )
    return {
        "rows": len(result),
        "train_rows": len(train),
        "test_rows": len(test),
        "columns": len(result.columns),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_features()
