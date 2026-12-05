"""Pure preprocessing functions: DataFrame in, DataFrame out."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path: str) -> pd.DataFrame:
    """Read the raw CSV file into a DataFrame."""
    return pd.read_csv(path)


MAX_MISSING_RATIO = 0.5
MAX_UNIQUE_RATIO = 0.5


def _is_unusable(col: pd.Series) -> bool:
    """True for columns that carry no signal: mostly missing, ID-like or free text."""
    if col.isna().mean() > MAX_MISSING_RATIO or col.nunique() == len(col):
        return True
    return not pd.api.types.is_numeric_dtype(col) and col.nunique() / len(col) > MAX_UNIQUE_RATIO


def clean_data(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Drop rows without target, duplicate rows and unusable feature columns."""
    df = df.dropna(subset=[target]).drop_duplicates()
    if df.empty:
        raise ValueError(f"no rows with a value in target column '{target}'")
    unusable = [c for c in df.columns if c != target and _is_unusable(df[c])]
    return df.drop(columns=unusable).reset_index(drop=True)


def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    """Build the (unfitted) feature transformer; imputes, scales numerics, one-hot encodes categoricals."""
    features = df.drop(columns=[target])
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical),
    ])
