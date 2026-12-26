"""Reproduce the documented FNFC preprocessing step for container initialization.

The public raw dataset must be supplied by the user at
<FNFC_DATA_DIR>/raw/FNFC.csv. This script never overwrites that source file.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_ROWS = 7060
EXPECTED_CLEAN_ROWS = 6794


def main() -> None:
    data_dir = Path(os.getenv("FNFC_DATA_DIR", "data"))
    raw_path = data_dir / "raw" / "FNFC.csv"
    processed_path = data_dir / "processed" / "FNFC_clean.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(
            "Initial data prerequisite missing: place the public FNFC.csv at "
            f"{raw_path} before running the init service."
        )

    raw = pd.read_csv(raw_path, encoding="latin-1")
    if list(raw.columns) != ["text", "class"] or len(raw) != EXPECTED_ROWS:
        raise ValueError(
            "FNFC.csv did not match the expected public source schema "
            "(7,060 rows; columns text and class)."
        )
    if raw.isna().sum().sum() != 0:
        raise ValueError("The public raw dataset contains missing values.")

    working = raw.rename(columns={"class": "original_class"}).copy()
    working["normalized_key"] = (
        working["text"]
        .astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    working["binary_label"] = np.where(
        working["original_class"].eq("F"), "Functional", "Non-Functional"
    )
    binary_labels_per_key = working.groupby("normalized_key")["binary_label"].nunique()
    conflicting_keys = binary_labels_per_key[binary_labels_per_key.gt(1)].index
    non_conflicting = working.loc[
        ~working["normalized_key"].isin(conflicting_keys)
    ].copy()
    clean = non_conflicting.drop_duplicates("normalized_key", keep="first")[
        ["text", "original_class", "binary_label"]
    ].copy()

    if len(conflicting_keys) != 13 or len(working) - len(non_conflicting) != 29:
        raise ValueError("Unexpected binary-label conflict count in FNFC source.")
    if len(clean) != EXPECTED_CLEAN_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_CLEAN_ROWS:,} cleaned rows, found {len(clean):,}."
        )
    if clean.isna().sum().sum() != 0 or clean["text"].astype("string").str.strip().eq("").any():
        raise ValueError("Cleaned dataset validation failed.")

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(processed_path, index=False, encoding="utf-8")
    print(
        "Prepared FNFC_clean.csv: "
        f"{len(raw):,} raw rows -> {len(clean):,} cleaned rows; "
        "29 conflicting rows excluded."
    )


if __name__ == "__main__":
    main()
