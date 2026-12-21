"""Download the dataset from TensorFlow's public copy and check that it is complete.

The original is https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, which
needs a Kaggle account.
"""

from __future__ import annotations

import urllib.request

import pandas as pd

from src.config import RAW_DATA_PATH, TARGET

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
# Row and fraud counts published on the Kaggle page.
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492


def main() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = RAW_DATA_PATH.with_suffix(".part")
    urllib.request.urlretrieve(URL, partial)
    df = pd.read_csv(partial)
    found = (len(df), int(df[TARGET].sum()))
    if found != (EXPECTED_ROWS, EXPECTED_FRAUDS):
        partial.unlink()
        raise SystemExit(f"Unexpected dataset: (rows, frauds) = {found}")
    partial.rename(RAW_DATA_PATH)
    print(f"Saved {RAW_DATA_PATH}: {found[0]} rows, {found[1]} frauds")


if __name__ == "__main__":
    main()
