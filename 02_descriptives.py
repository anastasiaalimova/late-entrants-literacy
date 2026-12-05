"""Step 2: descriptive group comparison (no covariates, no clustering).

Means, SDs, n per group and Cohen's d (late minus regular entrants)
with approximate 95% CIs.
"""
import pandas as pd

from utils import cohens_d, load_processed, save_table

MEASURES = [
    ("German", "R-FIT", "Error identification", "rfit_error_id"),
    ("German", "R-FIT", "Correct marks", "rfit_correct"),
    ("English", "TESS", "Spelling score", "tess_spelling"),
    ("English", "TESS", "Grammar (correct)", "tess_grammar"),
    ("English", "TESS", "Word reading (correct)", "tess_word"),
    ("English", "TESS", "Sentence reading (correct)", "tess_sentence"),
    ("English", "TESS", "Text reading (correct)", "tess_text"),
    ("German", "LGVT", "Comprehension", "lgvt_comprehension"),
    ("German", "LGVT", "Accuracy (%)", "lgvt_accuracy"),
    ("German", "LGVT", "Items processed", "lgvt_items"),
    ("German", "LGVT", "Reading speed (words)", "lgvt_speed_words"),
    ("-", "Serial order", "Forward span", "span_forward"),
    ("-", "Serial order", "Backward span", "span_backward"),
]


def main() -> None:
    d = load_processed()
    reg, late = d[d.late == 0], d[d.late == 1]
    rows = []
    for lang, test, label, var in MEASURES:
        a, b = reg[var].dropna(), late[var].dropna()
        dd, lo, hi = cohens_d(a, b)
        rows.append({
            "language": lang, "test": test, "measure": label,
            "regular_mean": a.mean(), "regular_sd": a.std(), "regular_n": len(a),
            "late_mean": b.mean(), "late_sd": b.std(), "late_n": len(b),
            "d": dd, "d_ci_low": lo, "d_ci_high": hi,
        })
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string(index=False))
    save_table(tab, "02_descriptives_by_group")


if __name__ == "__main__":
    main()
