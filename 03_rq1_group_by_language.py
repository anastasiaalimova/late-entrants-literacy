"""Step 3 (RQ1): do late and regular entrants differ in spelling and reading
between German (language of schooling) and English (taught foreign language)?

Model (linear mixed model, REML), long format with one row per child x language:
    z ~ late * L + grade6 * L + age_c * L
    random intercept for class, variance component for child (nested in class)
where L codes language. Outcomes are z-standardised within the analysis sample,
so effects are in SD units. Grade and age may differ in their effect by language.

The model is fitted twice, once with English and once with German as reference,
to obtain the group effect in each language with its own CI.
The interaction is reported from the English-reference fit (German minus English).

R / lme4 equivalent:
    lmer(z ~ late * L + grade6 * L + age_c * L + (1 | class_id) + (1 | child_id))
"""
import warnings

import pandas as pd
import statsmodels.formula.api as smf

from utils import load_processed, save_table, zscore

warnings.filterwarnings("ignore")

COMPARISONS = [
    # label, German outcome, English outcome
    ("Spelling: R-FIT vs TESS spelling", "rfit_error_id", "tess_spelling"),
    ("Reading A: LGVT comprehension vs TESS text reading", "lgvt_comprehension", "tess_text"),
    ("Reading B: LGVT comprehension vs TESS reading composite", "lgvt_comprehension", "tess_read_composite"),
    ("Reading C: LGVT accuracy vs TESS text reading", "lgvt_accuracy", "tess_text"),
]

SAMPLES = {
    "main": lambda d: d,
    "excl. entry grade = current grade": lambda d: d[d.flag_entry_eq_grade == 0],
    "excl. grade 5 with entry grade 5": lambda d: d[~((d.grade == 5) & (d.entry_grade == 5))],
}


def fit_group_by_language(df: pd.DataFrame, ger: str, eng: str) -> dict:
    df = df.dropna(subset=["late", "age"]).copy()
    df["z_ger"] = zscore(df[ger])
    df["z_eng"] = zscore(df[eng])
    long = df.melt(
        id_vars=["child_id", "class_id", "late", "grade6", "age"],
        value_vars=["z_ger", "z_eng"], var_name="lang", value_name="z",
    ).dropna(subset=["z"])
    long["age_c"] = long["age"] - long["age"].mean()

    res = {}
    for ref in ["English", "German"]:
        # L = 1 for the non-reference language
        long["L"] = (long["lang"] == ("z_ger" if ref == "English" else "z_eng")).astype(int)
        m = smf.mixedlm(
            "z ~ late * L + grade6 * L + age_c * L",
            long, groups=long["class_id"],
            vc_formula={"child": "0 + C(child_id)"},
        ).fit(reml=True)
        ci = m.conf_int()
        res[f"gap_{ref}"] = (m.params["late"], ci.loc["late", 0], ci.loc["late", 1], m.pvalues["late"])
        if ref == "English":
            res["interaction"] = (m.params["late:L"], ci.loc["late:L", 0], ci.loc["late:L", 1], m.pvalues["late:L"])
    res["n_children"] = long["child_id"].nunique()
    res["n_late"] = long.loc[long.late == 1, "child_id"].nunique()
    res["n_obs"] = len(long)
    res["n_classes"] = long["class_id"].nunique()
    return res


def main() -> None:
    d = load_processed()
    # English reading composite: mean of z-scores of word, sentence and text reading
    d["tess_read_composite"] = d[["tess_word", "tess_sentence", "tess_text"]].apply(zscore).mean(axis=1)

    rows = []
    for sample_name, select in SAMPLES.items():
        for label, ger, eng in COMPARISONS:
            r = fit_group_by_language(select(d), ger, eng)
            for effect, key in [("Gap in German", "gap_German"),
                                ("Gap in English", "gap_English"),
                                ("Interaction (German - English)", "interaction")]:
                b, lo, hi, p = r[key]
                rows.append({
                    "sample": sample_name, "comparison": label, "effect": effect,
                    "b_SD": b, "ci_low": lo, "ci_high": hi, "p": p,
                    "n_children": r["n_children"], "n_late": r["n_late"],
                    "n_obs": r["n_obs"], "n_classes": r["n_classes"],
                })
            print(f"== [{sample_name}] {label} (children={r['n_children']}, late={r['n_late']})")
            for effect, key in [("Gap in German", "gap_German"), ("Gap in English", "gap_English"),
                                ("Interaction", "interaction")]:
                b, lo, hi, p = r[key]
                print(f"   {effect:15s} b = {b:+.2f} [{lo:+.2f}, {hi:+.2f}], p = {p:.4f}")
    save_table(pd.DataFrame(rows), "03_rq1_group_by_language")


if __name__ == "__main__":
    main()
