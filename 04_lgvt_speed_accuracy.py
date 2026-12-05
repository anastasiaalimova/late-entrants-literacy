"""Step 4 (RQ1, German reading in detail): do late entrants read less text
(volume) or choose the correct word less often (accuracy)?

Volume:   linear mixed model  items ~ late + grade6 + age_c, random intercept for class
Accuracy: binomial GEE (logit, exchangeable correlation within class)
          n_correct / items ~ late + grade6 + age_c      (and + items_c)
Exploratory: late x grade6 for volume and accuracy.

Note: a binomial GLMM would be the closer equivalent of the mixed models in
step 3; in R: glmer(cbind(n_correct, items - n_correct) ~ late + grade6 + age_c
+ (1 | class_id), family = binomial).
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from utils import load_processed, save_table

warnings.filterwarnings("ignore")


def main() -> None:
    d = load_processed().dropna(subset=["late", "age", "lgvt_items", "lgvt_n_correct"]).copy()
    d["items"] = d["lgvt_items"].astype(int)
    d["n_correct"] = d["lgvt_n_correct"].astype(int)
    d["n_wrong"] = d["items"] - d["n_correct"]
    d["age_c"] = d["age"] - d["age"].mean()
    d["items_c"] = d["items"] - d["items"].mean()
    print(f"n = {len(d)} children ({int(d.late.sum())} late entrants), {d.class_id.nunique()} classes")

    rows = []

    def add(model_name, term, est, lo, hi, p, scale):
        rows.append({"model": model_name, "term": term, "estimate": est,
                     "ci_low": lo, "ci_high": hi, "p": p, "scale": scale})
        print(f"  {model_name:38s} {term:12s} {est:+.3f} [{lo:+.3f}, {hi:+.3f}] p = {p:.4f} ({scale})")

    # Volume
    for name, formula, terms in [
        ("Volume", "items ~ late + grade6 + age_c", ["late", "grade6", "age_c"]),
        ("Volume, late x grade (exploratory)", "items ~ late * grade6 + age_c", ["late:grade6"]),
    ]:
        m = smf.mixedlm(formula, d, groups=d["class_id"]).fit()
        ci = m.conf_int()
        for t in terms:
            add(name, t, m.params[t], ci.loc[t, 0], ci.loc[t, 1], m.pvalues[t], "items")
    sd_items = d["items"].std()
    m = smf.mixedlm("items ~ late + grade6 + age_c", d, groups=d["class_id"]).fit()
    print(f"  Volume effect of late entry in SD units: {m.params['late'] / sd_items:+.2f}")

    # Accuracy (binomial GEE; two-column outcome = successes, failures)
    for name, formula, terms in [
        ("Accuracy", "n_correct + n_wrong ~ late + grade6 + age_c", ["late", "grade6", "age_c"]),
        ("Accuracy, controlling volume", "n_correct + n_wrong ~ late + grade6 + age_c + items_c", ["late", "items_c"]),
        ("Accuracy, late x grade (exploratory)", "n_correct + n_wrong ~ late * grade6 + age_c", ["late:grade6"]),
    ]:
        g = smf.gee(formula, "class_id", d, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = g.conf_int()
        for t in terms:
            add(name, t, np.exp(g.params[t]), np.exp(ci.loc[t, 0]), np.exp(ci.loc[t, 1]),
                g.pvalues[t], "odds ratio")

    # Observed accuracy (item-weighted and child-mean)
    for grp, sub in d.groupby("late"):
        label = "late" if grp == 1 else "regular"
        print(f"  Observed accuracy, {label}: item-weighted = {sub.n_correct.sum() / sub['items'].sum():.3f}, "
              f"mean of children = {sub.lgvt_accuracy.mean() / 100:.3f}")

    save_table(pd.DataFrame(rows), "04_lgvt_speed_accuracy")


if __name__ == "__main__":
    main()
