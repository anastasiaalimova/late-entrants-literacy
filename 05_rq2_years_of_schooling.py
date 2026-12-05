"""Step 5 (RQ2): are years in the German school system related to late
entrants' spelling and reading in German and English?

Late entrants only. years_german_school = current grade - grade of entry + 1.
Outcomes are z-standardised relative to the full grade 5-6 sample.
Model: OLS  z ~ years + grade6 + age_c, standard errors clustered by class.
Sensitivity: excluding children whose grade of entry equals their current grade.
"""
import warnings

import pandas as pd
import statsmodels.formula.api as smf

from utils import load_processed, save_table

warnings.filterwarnings("ignore")

OUTCOMES = [
    ("German", "Spelling (R-FIT)", "rfit_error_id"),
    ("German", "Reading comprehension (LGVT)", "lgvt_comprehension"),
    ("German", "Reading accuracy (LGVT)", "lgvt_accuracy"),
    ("English", "Spelling (TESS)", "tess_spelling"),
    ("English", "Text reading (TESS)", "tess_text"),
    ("English", "Sentence reading (TESS)", "tess_sentence"),
    ("English", "Word reading (TESS)", "tess_word"),
]


def main() -> None:
    full = load_processed()
    late = full[full.late == 1].copy()
    late["age_c"] = late["age"] - late["age"].mean()
    print(f"Late entrants: {len(late)}")
    print("Years in German school system:", late.years_german_school.value_counts().sort_index().to_dict())
    print(f"r(years, age) = {late[['years_german_school', 'age']].corr().iloc[0, 1]:.2f}, "
          f"r(years, grade 6) = {late[['years_german_school', 'grade6']].corr().iloc[0, 1]:.2f}")

    samples = {
        "all late entrants": late,
        "excl. entry grade = current grade": late[late.flag_entry_eq_grade == 0],
    }
    rows = []
    for sample_name, sub in samples.items():
        print(f"== {sample_name} (n = {len(sub)})")
        for lang, label, var in OUTCOMES:
            s = sub.dropna(subset=[var, "years_german_school", "age_c"]).copy()
            s["y"] = (s[var] - full[var].mean()) / full[var].std()
            r = s[["years_german_school", var]].corr().iloc[0, 1]
            m = smf.ols("y ~ years_german_school + grade6 + age_c", s).fit(
                cov_type="cluster", cov_kwds={"groups": s["class_id"]})
            b = m.params["years_german_school"]
            lo, hi = m.conf_int().loc["years_german_school"]
            p = m.pvalues["years_german_school"]
            rows.append({"sample": sample_name, "language": lang, "outcome": label, "n": len(s),
                         "r": r, "b_SD_per_year": b, "ci_low": lo, "ci_high": hi, "p": p})
            print(f"   {lang:7s} {label:30s} n={len(s):3d} r={r:+.2f} "
                  f"b/year={b:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.3f}")
    save_table(pd.DataFrame(rows), "05_rq2_years_of_schooling")


if __name__ == "__main__":
    main()
