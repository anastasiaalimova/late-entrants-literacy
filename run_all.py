"""Run the full pipeline: data cleaning, then all analyses."""
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

STEPS = [
    "01_prepare_data.py",
    "02_descriptives.py",
    "03_rq1_group_by_language.py",
    "04_lgvt_speed_accuracy.py",
    "05_rq2_years_of_schooling.py",
]

for step in STEPS:
    print(f"\n{'=' * 70}\n{step}\n{'=' * 70}")
    runpy.run_path(str(SRC / step), run_name="__main__")
