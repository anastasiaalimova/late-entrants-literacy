"""Step 1: data cleaning.

Reads the raw norming-study file and writes the analysis sample
(data/processed/analysis_sample.csv). The processed file contains
pupil-level data and must not be committed.

Cleaning rules
--------------
1. Sample: grades 5 and 6 only (grade 7 completed no German tests).
2. Group (self-report): "Gehst du seit der 1. Klasse in Deutschland zur Schule?"
   SchuleDE == 1 -> regular entrant (late = 0)
   SchuleDE  > 1 -> late entrant    (late = 1); value = grade of entry (follow-up question)
   SchuleDE missing -> group unknown (late = NaN; excluded from group analyses)
3. Years in the German school system (late entrants only):
   current grade - grade of entry + 1
4. Flag for sensitivity analyses: grade of entry equals current grade.
5. Invalid LGVT sessions (all LGVT scores set to missing):
   0 items answered, missing speed score, or session duration < 300 s.
   The original outlier flags in the raw file (outlier.lgvt / outlier.rfit) are NOT used.
6. Backward span: WR.score == 1.0 is impossible (task starts at length 3) -> missing.
7. LGVT number correct is reconstructed as round(accuracy% / 100 * items processed),
   because the raw file stores accuracy only as a percentage.
"""
import numpy as np
import pandas as pd

from utils import PROCESSED_DATA, RAW_DATA

# Raw column name -> analysis name
OUTCOMES = {
    # German spelling (R-FIT 5-6)
    "dimension.errorIdentification.raw": "rfit_error_id",   # correct - incorrect - editing errors
    "dimension.correct.raw": "rfit_correct",
    # English (TESS)
    "Sp.score": "tess_spelling",       # correctly marked errors - false marks
    "Gr.correct": "tess_grammar",
    "WL.correct": "tess_word",
    "SL.correct": "tess_sentence",
    "GL.correct": "tess_text",
    # German reading (LGVT 5-12+)
    "dimension.reading_comprehension.raw": "lgvt_comprehension",
    "dimension.reading_accuracy.raw": "lgvt_accuracy",
    "lgvt.responded": "lgvt_items",
    "dimension.reading_speed.raw": "lgvt_speed_words",
    # Serial order memory
    "WS.score": "span_forward",
    "WR.score": "span_backward",
}
LGVT_VARS = ["lgvt_comprehension", "lgvt_accuracy", "lgvt_items", "lgvt_speed_words"]


def main() -> None:
    raw = pd.read_excel(RAW_DATA)
    print(f"Raw file: {len(raw)} rows")

    d = raw[raw["Klassenstufe"].isin([5, 6])].copy()
    print(f"Grades 5-6: {len(d)}")

    out = pd.DataFrame({
        "child_id": d["merge.index"],
        "school": d["Schule"],
        "class_id": d["Schule"].astype(str) + "_" + d["Nummer"].astype(str),
        "grade": d["Klassenstufe"],
        "grade6": (d["Klassenstufe"] == 6).astype(int),
        "age": pd.to_numeric(d["Alter"].astype(str).str.replace("über 14", "15"), errors="coerce"),
        "sex": d["Geschlecht"],
        "entry_grade": d["SchuleDE"],
        "duration_lgvt": d["Duration_LGVT"],
        "duration_rfit": d["Duration_RFIT"],
    })
    for raw_name, new_name in OUTCOMES.items():
        out[new_name] = pd.to_numeric(d[raw_name], errors="coerce")

    # 2. Group
    out["late"] = np.select(
        [out["entry_grade"] == 1, out["entry_grade"] > 1], [0, 1], default=np.nan
    )
    # 3. Years in the German school system (late entrants only)
    out["years_german_school"] = np.where(
        out["late"] == 1, out["grade"] - out["entry_grade"] + 1, np.nan
    )
    # 4. Sensitivity flag
    out["flag_entry_eq_grade"] = (out["entry_grade"] == out["grade"]).astype(int)

    # 5. Invalid LGVT sessions
    invalid = (
        (out["lgvt_items"] == 0)
        | out["lgvt_speed_words"].isna()
        | (out["duration_lgvt"] < 300)
    )
    out["lgvt_invalid"] = invalid.astype(int)
    out.loc[invalid, LGVT_VARS] = np.nan

    # 6. Impossible backward span value
    out.loc[out["span_backward"] == 1.0, "span_backward"] = np.nan

    # 7. LGVT number correct
    out["lgvt_n_correct"] = np.round(out["lgvt_accuracy"] / 100 * out["lgvt_items"])

    # Log
    print(f"Regular entrants: {int((out.late == 0).sum())}")
    print(f"Late entrants:    {int((out.late == 1).sum())}")
    print(f"Group unknown (missing SchuleDE): {int(out.late.isna().sum())}")
    print(f"Invalid LGVT sessions set to missing: {int(invalid.sum())}")
    print(f"Classes: {out.class_id.nunique()}, schools: {out.school.nunique()}")

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED_DATA, index=False)
    print(f"Saved: {PROCESSED_DATA}")


if __name__ == "__main__":
    main()
