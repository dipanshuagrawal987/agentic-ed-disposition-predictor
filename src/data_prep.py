"""Build the table from the raw NEISS 2023 file, make the fixed train/test split, mask narratives, and measure leakage.

Run:  .venv/Scripts/python.exe -m src.data_prep
"""
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DISPO_MAP, PROCESSED, RAW, REF, REPORTS, SEED, SPLITS
from src.masking import MASK_PATTERNS, mask
from src.products import category_of


def build_frame() -> pd.DataFrame:
    df = pd.read_csv(RAW / "neiss2023.csv", encoding="utf-8-sig", low_memory=False)
    df = df[~df["Disposition"].isin([6, 9])].copy()          # original file order kept
    df["Disposition"] = df["Disposition"].map(DISPO_MAP).astype(int)
    for c in ("Body_Part_2", "Diagnosis_2"):
        df[c] = df[c].fillna(0).astype(int)
    for i in (1, 2, 3):
        df[f"Product_{i}"] = df[f"Product_{i}"].fillna(0).astype(int)
        df[f"C_Product_{i}"] = df[f"Product_{i}"].map(category_of).astype(int)
    df = df.reset_index(drop=True)
    return df


def verify(df: pd.DataFrame) -> None:
    """Optional check against an earlier preprocessed table, if data/raw/new_neiss.csv is present."""
    if not (RAW / "new_neiss.csv").exists():
        print("new_neiss.csv not found: skipping the optional cross-check.")
        return
    ref = pd.read_csv(RAW / "new_neiss.csv")
    assert len(ref) == len(df), f"row count differs: {len(ref)} vs {len(df)}"
    cols = ["Age", "Gender", "Hispanic", "Body_Part", "Diagnosis", "Body_Part_2", "Diagnosis_2",
            "Location", "Fire_Involvement", "Alcohol", "Drug", "Disposition",
            "C_Product_1", "C_Product_2", "C_Product_3"]
    bad = [c for c in cols if not np.array_equal(ref[c].to_numpy(), df[c].to_numpy())]
    if bad:
        for c in bad:
            n = int((ref[c].to_numpy() != df[c].to_numpy()).sum())
            print(f"  MISMATCH {c}: {n} rows differ")
        sys.exit("Verification FAILED - stopping.")
    print(f"Verification passed: {len(cols)} columns identical to new_neiss.csv, {len(df):,} rows, same order.")


def leakage_table(texts: pd.Series, y: pd.Series) -> pd.DataFrame:
    rows = {}
    for p in MASK_PATTERNS:
        rx = re.compile(r"(?<![A-Za-z0-9])" + p + r"(?![A-Za-z0-9])", re.IGNORECASE)
        hit = texts.str.contains(rx, na=False)
        rows[p] = hit.groupby(y).mean() * 100
    t = pd.DataFrame(rows).T
    t.columns = [f"class_{c}_%" for c in t.columns]
    return t.round(3)


def main():
    df = build_frame()
    print(f"Rebuilt frame: {df.shape}")
    verify(df)

    tr, te = train_test_split(df, test_size=0.30, stratify=df["Disposition"], random_state=SEED)
    print(f"Split: train {len(tr):,} / test {len(te):,}")
    assert (len(tr), len(te)) == (230_827, 98_927)
    tr[["CPSC_Case_Number"]].to_csv(SPLITS / "train_ids.csv", index=False)
    te[["CPSC_Case_Number"]].to_csv(SPLITS / "test_ids.csv", index=False)

    df["Narrative_masked"] = df["Narrative_1"].map(mask)
    df["split"] = "train"
    df.loc[te.index, "split"] = "test"
    df["test_order"] = -1
    df.loc[te.index, "test_order"] = np.arange(len(te))   # position in the test set
    keep = ["CPSC_Case_Number", "split", "test_order", "Narrative_masked", "Disposition",
            "Age", "Gender", "Hispanic", "Body_Part", "Diagnosis", "Body_Part_2", "Diagnosis_2",
            "Product_1", "Product_2", "Product_3", "C_Product_1", "C_Product_2", "C_Product_3",
            "Location", "Fire_Involvement", "Alcohol", "Drug"]
    df[keep].to_parquet(PROCESSED / "neiss_masked.parquet", index=False)

    # Leakage: before vs after masking (all 5 classes + full data)
    before = leakage_table(df["Narrative_1"], df["Disposition"])
    after = leakage_table(df["Narrative_masked"], df["Disposition"])
    before.to_csv(REPORTS / "leakage_before_mask.csv")
    after.to_csv(REPORTS / "leakage_after_mask.csv")
    print("\nLeakage BEFORE masking (max % per class):\n", before.max().to_string())
    print("\nLeakage AFTER masking (max % per class):\n", after.max().to_string())
    worst = after.to_numpy().max()
    print(f"\nWorst cell after masking: {worst:.3f}%  ->  {'PASS' if worst <= 0.5 else 'FAIL'} (limit 0.5%)")
    print(f"Masked example: {df['Narrative_masked'].iloc[0]}")


if __name__ == "__main__":
    main()
