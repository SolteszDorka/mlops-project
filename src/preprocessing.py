"""Pure preprocessing functions: DataFrame in, DataFrame out."""
from pathlib import Path
from typing import cast

import pandas as pd
from sklearn.compose import ColumnTransformer  # pyright: ignore[reportMissingTypeStubs]
from sklearn.impute import SimpleImputer  # pyright: ignore[reportMissingTypeStubs]
from sklearn.model_selection import (  # pyright: ignore[reportMissingTypeStubs]
    train_test_split,  # pyright: ignore[reportUnknownVariableType]
)
from sklearn.pipeline import Pipeline  # pyright: ignore[reportMissingTypeStubs]
from sklearn.preprocessing import (  # pyright: ignore[reportMissingTypeStubs]
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.config import Config, load_config


def load_data(path: str) -> pd.DataFrame:
    """Read the raw CSV file into a DataFrame."""
    return pd.read_csv(path)


MAX_MISSING_RATIO = 0.5
MAX_UNIQUE_RATIO = 0.5
MIN_DATE_PARSE_RATIO = 0.95


def is_date_column(col: pd.Series) -> bool:
    """True for a text column whose values (almost) all parse as ISO dates."""
    values = col.dropna()
    if pd.api.types.is_numeric_dtype(col) or values.empty:
        return False
    parsed = pd.to_datetime(values, errors="coerce", format="ISO8601")
    return float(parsed.notna().mean()) >= MIN_DATE_PARSE_RATIO


def date_parts(frame: pd.DataFrame) -> pd.DataFrame:
    """Year, month and day of week of every date column; unparseable values become NaN."""
    parts: dict[str, pd.Series] = {}
    for column in frame.columns:
        dates = pd.to_datetime(frame[column], errors="coerce", format="ISO8601")
        parts[f"{column}_year"] = dates.dt.year
        parts[f"{column}_month"] = dates.dt.month
        parts[f"{column}_dayofweek"] = dates.dt.dayofweek
    return pd.DataFrame(parts, index=frame.index)


def _is_unusable(col: pd.Series) -> bool:
    """True for columns that carry no signal: mostly missing, ID-like or free text (dates are kept)."""
    if float(col.isna().mean()) > MAX_MISSING_RATIO:
        return True
    if is_date_column(col):
        return False
    n_unique = int(col.nunique())
    # all-unique integers or strings are IDs; all-unique floats are usually real measurements
    if n_unique == len(col) and not pd.api.types.is_float_dtype(col):
        return True
    return not pd.api.types.is_numeric_dtype(col) and n_unique / len(col) > MAX_UNIQUE_RATIO


def clean_data(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Drop rows without target, duplicate rows and unusable feature columns."""
    df = df.dropna(subset=[target]).drop_duplicates()
    if df.empty:
        raise ValueError(f"no rows with a value in target column '{target}'")
    unusable = [c for c in df.columns if c != target and _is_unusable(df[c])]
    return df.drop(columns=unusable).reset_index(drop=True)


def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    """Build the (unfitted) feature transformer: numerics, categoricals and dates (year/month/weekday)."""
    features = df.drop(columns=[target])
    numeric = features.select_dtypes(include="number").columns.tolist()
    dates = [c for c in features.columns if c not in numeric and is_date_column(features[c])]
    categorical = [c for c in features.columns if c not in numeric and c not in dates]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
        ("date", Pipeline([("parts", FunctionTransformer(date_parts)), ("impute", SimpleImputer(strategy="median"))]),
         dates),
    ])


MAX_CLASSES_FOR_STRATIFY = 20


def split_data(df: pd.DataFrame, target: str, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-seed holdout split; stratified when the target looks like a class label."""
    labels = df[target]
    stratify = labels if int(labels.nunique()) <= MAX_CLASSES_FOR_STRATIFY else None
    train, test = cast(
        tuple[pd.DataFrame, pd.DataFrame],
        train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify),
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_processed(train: pd.DataFrame, test: pd.DataFrame, out_dir: str) -> None:
    """Write train.csv and test.csv into out_dir."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    train.to_csv(Path(out_dir) / "train.csv", index=False)
    test.to_csv(Path(out_dir) / "test.csv", index=False)


def run(cfg: Config | None = None) -> None:
    """Full preprocessing step: load, clean, split, save (DVC preprocess stage)."""
    cfg = cfg or load_config()
    df = clean_data(load_data(cfg.data.raw_path), cfg.data.target)
    train, test = split_data(df, cfg.data.target, cfg.data.test_size, cfg.data.seed)
    save_processed(train, test, cfg.data.processed_dir)


if __name__ == "__main__":
    run()
