"""Pure preprocessing functions: DataFrame in, DataFrame out."""
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Read the raw CSV file into a DataFrame."""
    return pd.read_csv(path)
