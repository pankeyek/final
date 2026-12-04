# Retention Radar: interface notes (final prototype)

Run: `pip install -r requirements.txt` then `streamlit run app.py`.
The previous interface is kept as `app_v1_legacy.py`. Model code (`fevs_logistic_regression.py`,
`export_models.py`, `hr_core.py`) is unchanged.

## Structure
- **Overview** (main): one organization; reported vs estimated leaving; "Start here"; units ranked; pick a unit.
- **Unit detail** (main): leaving intention vs organization and government; what is different here;
  what-if; suggested follow-up; download a unit summary.
- **Drivers**, **Model trust**, **Data & privacy** (supporting).

## Labels on every number
- **Reported**: survey answers to the leaving question (weighted with POSTWT).
- **Estimated**: the model's average probability from workplace answers only.
- **Pattern**: associations from the analysis (not causes).

## Design decisions (and why)
1. **Demo data = real units, held-out respondents only.** `build_demo_units.py` rebuilds the team's exact
   80/20 split (same cleaning, SEED 67) and keeps only the 20% test respondents of four departments
   (AG, HE, IN, TR) with their real sub-agency. Check: the saved model gives test AUC 0.7835 on this split
   (bundle reports 0.7825). The old demo grouped people by predicted risk, which made unit checks flattering.
2. **"What is different here" only uses questions with OR < 1** for the chosen kind of leaving. Questions with
   OR > 1 (e.g. Q37 mission, Q62 respect for leaders) are negative in the simple data but flip once correlated
   questions are held equal; shown as drivers they would read as "worse answers = less risk".
3. **Q70, Q72, Q46 are marked "close to the outcome"** in Drivers and can be removed from unit comparisons
   (Data & privacy toggle). Final decision waits for the with/without experiment.
4. **Hide the leaving question** (toggle) simulates a short pulse survey: only estimates remain. This is where
   the model adds something ordinary aggregation cannot.
5. **Unit-level check** (Model trust): estimated vs reported per unit, gap by unit size, rank agreement.
   Default minimum group size 100 and risk tiers (±2 points vs government-wide) are provisional.
6. **Follow-up suggestions are rules written by the team** (`rr/followup.py`), not model output.

## Files
- `app.py`: navigation. `rr/data.py`: loading, scoring, group summaries. `rr/ui.py`: styles and charts.
- `rr/views/`: one file per page. `rr/followup.py`: suggestion rules. `.streamlit/config.toml`: theme.
