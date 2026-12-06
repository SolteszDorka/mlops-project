"""Tests for scripts/simulate_traffic.py."""
import pandas as pd

from scripts.simulate_traffic import shifted_records


def test_numeric_columns_are_shifted_and_nan_becomes_none() -> None:
    """Numeric values move (integers stay whole), categoricals stay, NaN becomes None, target is dropped."""
    test = pd.DataFrame({
        "adr": [1.0, 2.0, None], "lead_time": [10, 20, 30], "hotel": ["City Hotel", "Resort Hotel", "City Hotel"],
        "is_canceled": [0, 1, 0],
    })
    records = shifted_records(test, "is_canceled", shift=1.0)
    assert set(records[0]) == {"adr", "lead_time", "hotel"}
    assert records[0]["adr"] == 1.0 + pd.Series([1.0, 2.0]).std()
    assert records[0]["lead_time"] == 20 and isinstance(records[0]["lead_time"], int)
    assert records[2]["adr"] is None and records[1]["hotel"] == "Resort Hotel"
