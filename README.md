# Decision Support System: AHP vs TOPSIS

A Streamlit web application that helps an organization choose between several alternatives
using **two multi-criteria decision techniques** from the DSS course:

1. **AHP** (Analytical Hierarchy Process)
2. **TOPSIS** (Technique for Order Preference by Similarity to Ideal Solution)

Both techniques solve the **same business problem**, and the app compares their results.

> Example case included: a logistics company choosing an ERP software vendor
> (Cost, Quality, Time, Risk, Expected Profit). Replace it with your team's own case.

## Features
- **A. Problem Definition**: company, business problem, objective, alternatives and descriptions
- **B. Data Input**: criteria (benefit/cost), decision matrix, pairwise comparison of criteria (Saaty 1-9)
- **C. Apply Decision Techniques**: every step of AHP and TOPSIS shown (matrices, weights, CR, distances...)
- **D. Results & Recommendation**: ranking, charts, comparison of the two techniques, explanation,
  sensitivity analysis, CSV download
- Users can add/delete alternatives and criteria and edit every value; results update automatically.
- Algorithms are implemented from scratch with NumPy (no black-box MCDM library).

## Project structure
```
app.py                  Streamlit interface (the DSS)
dss/ahp.py              AHP algorithm
dss/topsis.py           TOPSIS algorithm
dss/analysis.py         Comparison (Spearman, consensus rank) and sensitivity analysis
dss/defaults.py         Example case data (edit this for your own case)
tests/                  Unit tests (pytest)
docs/PRESENTATION_OUTLINE.md   Slide-by-slide outline for the required presentation
requirements.txt        Dependencies
```

## Run locally
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Run the tests
```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy online (Streamlit Community Cloud, free)
1. Push this repository to GitHub (public repo).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repo, branch `main`, main file `app.py`, then **Deploy**.

## How the algorithms work
**AHP**: build the criteria pairwise matrix `A` (a_ji = 1/a_ij) -> weights `w` (principal eigenvector)
-> `CI = (λmax - n)/(n - 1)`, `CR = CI/RI` (must be < 0.10) -> local priorities of the alternatives per
criterion (ratio of values, inverted for cost criteria) -> `Score_i = Σ w_j · local_ij`.

**TOPSIS**: vector-normalise `r = x/√Σx²` -> weight `v = w·r` -> ideal `A+` and anti-ideal `A-`
(per benefit/cost) -> `D+`, `D-` (Euclidean) -> closeness `C = D-/(D+ + D-)`.

## Team
| Name | Student ID | Role |
|------|-----------|------|
| ...  | ...       | ...  |
