"""Send a few hundred /predict requests from the holdout set, with shifted numeric values, so drift becomes visible."""
import argparse
import os

import httpx
import pandas as pd

from src.config import load_config

SHIFT_STD = 0.7  # how many standard deviations the numeric columns move


def shifted_records(test: pd.DataFrame, target: str, shift: float = SHIFT_STD) -> list[dict[str, object]]:
    """Feature records from the test set; numeric columns move by `shift` standard deviations (ints stay ints)."""
    features = test.drop(columns=[target])
    for column in features.select_dtypes(include="number").columns:
        moved = features[column] + shift * features[column].std()
        # integer columns (lead_time, nights, adults) must stay integers for the /predict schema
        features[column] = moved.round().astype("Int64") if pd.api.types.is_integer_dtype(features[column]) else moved
    return features.astype(object).where(features.notna(), None).to_dict(orient="records")


def main() -> None:
    """POST the shifted records to /predict in small batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8000"))
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--batch", type=int, default=10)
    args = parser.parse_args()
    cfg = load_config()
    test = pd.read_csv(f"{cfg.data.processed_dir}/test.csv")
    records = shifted_records(test, cfg.data.target)
    records = (records * (args.count // len(records) + 1))[:args.count]
    sent = 0
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for start in range(0, len(records), args.batch):
            response = client.post("/predict", json={"records": records[start:start + args.batch]})
            response.raise_for_status()
            sent += len(records[start:start + args.batch])
    print(f"sent {sent} records to {args.api}/predict")


if __name__ == "__main__":
    main()
