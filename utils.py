"""Shared paths and helper functions."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

# Raw data file (not included in the repository).
# Override with the environment variable LATE_ENTRANTS_DATA.
RAW_DATA = Path(os.environ.get(
    "LATE_ENTRANTS_DATA",
    ROOT / "data" / "raw" / "TessHogrefe_komplett_2025_06_13.xlsx",
))
PROCESSED_DATA = ROOT / "data" / "processed" / "analysis_sample.csv"
TABLES = ROOT / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def load_processed() -> pd.DataFrame:
    """Load the cleaned analysis sample written by 01_prepare_data.py."""
    if not PROCESSED_DATA.exists():
        raise FileNotFoundError(
            f"{PROCESSED_DATA} not found. Run 01_prepare_data.py first."
        )
    return pd.read_csv(PROCESSED_DATA)


def zscore(s: pd.Series) -> pd.Series:
    """Standardise a variable (mean 0, SD 1) within the data it is given."""
    return (s - s.mean()) / s.std(ddof=1)


def cohens_d(reference, comparison):
    """Cohen's d = (mean comparison - mean reference) / pooled SD,
    with an approximate 95% CI (Hedges & Olkin large-sample SE).
    Negative values: the comparison group scores lower."""
    a = pd.Series(reference).dropna()
    b = pd.Series(comparison).dropna()
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (b.mean() - a.mean()) / sp
    se = np.sqrt(1 / n1 + 1 / n2 + d ** 2 / (2 * (n1 + n2)))
    return d, d - 1.96 * se, d + 1.96 * se


def save_table(df: pd.DataFrame, name: str) -> None:
    path = TABLES / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"\nSaved: {path.relative_to(ROOT)}")
