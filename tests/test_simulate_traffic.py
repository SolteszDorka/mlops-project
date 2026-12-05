"""Tests for scripts/simulate_traffic.py."""
import pandas as pd

from scripts.simulate_traffic import shifted_records


def test_numeric_columns_are_shifted_and_nan_becomes_none() -> None:
    """Numeric values move, categoricals stay, NaN is JSON-safe None, target is dropped."""
    test = pd.DataFrame({"x": [1.0, 2.0, None], "c": ["a", "b", "c"], "y": [0, 1, 0]})
    records = shifted_records(test, "y", shift=1.0)
    assert set(records[0]) == {"x", "c"}
    assert records[0]["x"] == 1.0 + pd.Series([1.0, 2.0]).std()
    assert records[2]["x"] is None and records[1]["c"] == "b"
