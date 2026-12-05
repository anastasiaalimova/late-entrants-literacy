# Late entrants to the German school system: German and English spelling and reading

Analysis code for a secondary analysis of data from a test-norming study
(grades 5–6, six German secondary schools). The study compares students who
entered the German school system after Grade 1 ("late entrants") with their
classmates who entered in Grade 1 ("regular entrants").

**The data are not included in this repository.** They are pupil-level test
data from a norming study and cannot be shared publicly. The code is provided
for transparency and reproducibility.

## Research questions

- **RQ1.** Do late and regular school entrants differ in spelling and reading
  between German (language of schooling) and English (school-taught foreign
  language)? If so, to what extent?
- **RQ2.** Are years in the German school system related to late entrants'
  spelling and reading in German and English?

The analyses are exploratory: research questions and analysis decisions were
formulated after initial inspection of the data.

## Measures

| Domain | German | English |
|---|---|---|
| Spelling | R-FIT 5–6 (error identification in a continuous text) | TESS spelling (error identification in single sentences) |
| Reading | LGVT 5–12+ (comprehension, accuracy, items processed) | TESS word, sentence and text reading |

Group membership is based on self-report: *"Gehst du seit der 1. Klasse in
Deutschland zur Schule?"*; children answering "no" were asked in which grade
they started school in Germany. Late entry is not equivalent to migration
background or another first language; the data contain no information on
language background or prior schooling.

## Repository structure

```
├── run_all.py                     # runs all steps in order
├── requirements.txt
├── utils.py                       # paths and helper functions
├── 01_prepare_data.py             # data cleaning
├── 02_descriptives.py             # group means, SDs, Cohen's d
├── 03_rq1_group_by_language.py    # RQ1: group × language mixed models
├── 04_lgvt_speed_accuracy.py      # RQ1: German reading, volume vs. accuracy
├── 05_rq2_years_of_schooling.py   # RQ2: years in the German school system
├── data/raw/                      # place the raw data file here (create; not shared)
├── data/processed/                # cleaned analysis sample (generated, not shared)
└── outputs/tables/                # result tables as CSV (generated)
```

## How to run

1. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
2. Create the folder `data/raw/` and put the raw data file there (expected name:
   `TessHogrefe_komplett_2025_06_13.xlsx`), or set the environment variable
   `LATE_ENTRANTS_DATA` to its path.
3. Run the full pipeline:
   ```
   python run_all.py
   ```
   Result tables are written to `outputs/tables/`.

## Data cleaning (`01_prepare_data.py`)

1. Grades 5 and 6 only (grade 7 completed no German tests).
2. Group: `SchuleDE` = 1 → regular entrant; > 1 → late entrant; missing → group
   unknown (excluded from group analyses).
3. Years in the German school system (late entrants): current grade − grade of
   entry + 1.
4. Sensitivity flag: grade of entry equals current grade.
5. Invalid LGVT sessions (0 items answered, missing speed score, or duration
   < 300 s): all LGVT scores set to missing. The original outlier flags in the
   raw file are not used.
6. Backward span value 1.0 (impossible; the task starts at length 3) set to
   missing.
7. LGVT number correct reconstructed as round(accuracy % / 100 × items processed).

Raw scores are analysed throughout. T values in the raw file were derived from
the same sample, separately by grade, and are therefore not used.

## Analyses

- **Descriptives:** group means and SDs; Cohen's d (late − regular) with
  approximate 95% CIs.
- **RQ1:** linear mixed models (REML) in long format, outcomes z-standardised
  within the analysis sample:
  `z ~ late * language + grade6 * language + age * language`,
  random intercepts for class and child. Fitted with English and with German as
  reference category to obtain each language's group effect with its CI.
  Sensitivity analyses exclude (a) children whose grade of entry equals their
  current grade and (b) grade-5 children with grade of entry 5.
- **RQ1, German reading:** linear mixed model for items processed; binomial GEE
  (logit, exchangeable correlation within class) for accuracy, with and without
  items processed as covariate.
- **RQ2:** late entrants only; OLS of z-scored outcomes on years in the German
  school system, grade and age, with class-clustered standard errors.

Equivalent R (lme4) specifications are given in the docstrings of the scripts.

## Software

Developed and tested with Python 3.13, pandas 3.0, numpy 2.5,
statsmodels 0.15, openpyxl 3.1.

## Data protection

Do not add raw or processed data to this repository. `.gitignore` excludes
data files and generated outputs by default.
