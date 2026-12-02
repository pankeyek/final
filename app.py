"""
FEVS retention insights: HR prototype (Streamlit).

Pages
    Overview              how many employees are considering leaving, and why, year by year
    What drives leaving   which survey questions matter most, overall and for each reason, and how that changed
    Team risk check       upload your own survey answers (same questions) -> expected leaving per unit,
                          what is different about a unit, and what-if scenarios
    Model quality         how accurate the model is, with confusion matrices and calibration
    About & privacy       what the numbers mean and the guardrails

Needs, in the same folder:
    logit_by_year_out/    written by fevs_logistic_regression.py   (Overview, Drivers, Model quality)
    models/               written by export_models.py              (Team risk check)

Run:  streamlit run app.py
"""

# =====================================================================================================
# IMPORTS AND SETTINGS
# =====================================================================================================
import os

import numpy as np
import pandas as pd
import streamlit as st

import hr_core as core

OUT_DIR = "logit_by_year_out"                  # outputs of fevs_logistic_regression.py
MODELS_DIR = "models"                          # outputs of export_models.py
DEFAULT_MIN_GROUP = 10                         # groups smaller than this are never shown

# One fixed colour per answer, the same in every chart ("any leaving" in neutral dark grey).
COLORS = {"any": "#3d3d3d", "other": "#257de0", "fedjob": "#f47230", "outside": "#00b894"}
TYPE_KEYS = ["any", "other", "fedjob", "outside"]

st.set_page_config(page_title="FEVS retention insights (prototype)", layout="wide")


# =====================================================================================================
# CACHED LOADERS  (read files once, reuse on every interaction)
# =====================================================================================================
@st.cache_data
def get_outputs():
    return core.load_outputs(OUT_DIR)


@st.cache_resource
def get_bundle(path):
    return core.load_bundle(path)


@st.cache_data
def read_csv(path):
    return pd.read_csv(path, low_memory=False)


def pct(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}%"


# =====================================================================================================
# PAGE: OVERVIEW
# =====================================================================================================
def page_overview(out):
    st.title("Who is considering leaving, and why")
    s = out["summary"]
    if s is None:
        st.info(f"No results yet. Run `python fevs_logistic_regression.py` so that `{OUT_DIR}/` exists.")
        return

    # --- Headline numbers for the latest year -------------------------------------------------------------
    latest = int(s.index.max())
    prev = latest - 1 if (latest - 1) in s.index else None
    share_col = {"any": "share_any_leaving", "other": "share_other", "fedjob": "share_fedjob",
                 "outside": "share_outside"}
    st.subheader(f"{latest}: share of employees considering leaving in the next year")
    for col, key in zip(st.columns(4), TYPE_KEYS):
        v = 100 * s.at[latest, share_col[key]]
        delta = None if prev is None else f"{100 * (s.at[latest, share_col[key]] - s.at[prev, share_col[key]]):+.1f} pts vs {prev}"
        col.metric(core.LABELS[key], f"{v:.1f}%", delta, delta_color="inverse")
    st.caption("Survey-weighted shares of FEVS respondents. A rise is shown in red.")

    # --- Trends ----------------------------------------------------------------------------------------------
    left, right = st.columns(2)
    with left:
        st.markdown("**Share considering leaving, by reason (%)**")
        df = pd.DataFrame({core.SHORT[k]: 100 * s[share_col[k]] for k in TYPE_KEYS})
        df.index = df.index.astype(str)
        st.line_chart(df, color=[COLORS[k] for k in TYPE_KEYS])
    with right:
        st.markdown("**How well each answer can be predicted (AUC; 0.5 = chance, 1 = perfect)**")
        df = pd.DataFrame({core.SHORT[k]: s[f"AUC_{k}"] for k in TYPE_KEYS})
        df.index = df.index.astype(str)
        st.line_chart(df, color=[COLORS[k] for k in TYPE_KEYS])

    if out["findings"]:
        with st.expander("Key findings (written by the analysis script)"):
            st.text(out["findings"])


# =====================================================================================================
# PAGE: WHAT DRIVES LEAVING
# =====================================================================================================
def page_drivers(out):
    st.title("What drives intent to leave")
    questions = out["questions"]
    if not questions:
        st.info(f"No question tables found in `{OUT_DIR}/`. Run `python fevs_logistic_regression.py` first.")
        return

    # --- Controls ------------------------------------------------------------------------------------------
    years = list(questions)
    c1, c2, c3 = st.columns([1, 3, 1])
    year = c1.selectbox("Survey year", years, index=len(years) - 1)
    key = c2.radio("Which answer?", ["overall"] + TYPE_KEYS[1:], horizontal=True,
                   format_func=lambda k: "All answers together" if k == "overall" else core.LABELS[k])
    n = c3.slider("Questions shown", 5, 30, 10)

    # --- Top questions ---------------------------------------------------------------------------------------
    q = questions[year].sort_values(f"importance_{key}", ascending=False).head(n)
    or_col = "OR_any" if key == "overall" else f"OR_{key}"
    alone_col = "alone_any" if key == "overall" else f"alone_{key}"
    table = pd.DataFrame({
        "Question": q["text"].where(q["text"].astype(bool), q["item"]),
        "Code": q["item"],
        "Importance": 100 * q[f"importance_{key}"],
        "Odds per answer point": q[or_col],
        "On its own (-1..1)": q[alone_col] if alone_col in q else np.nan,
    })
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "Question": st.column_config.TextColumn(width="large"),
        "Importance": st.column_config.ProgressColumn(
            "Share of importance", format="%.1f%%", min_value=0.0,
            max_value=float(max(table["Importance"].max(), 1.0))),
        "Odds per answer point": st.column_config.NumberColumn(format="%.2f"),
        "On its own (-1..1)": st.column_config.NumberColumn(format="%+.2f"),
    })
    st.caption("**Share of importance**: how much the model relies on the question (all questions add up to 100%). "
               "**Odds per answer point**: 0.80 means each step up in agreement/satisfaction goes with 20% lower odds "
               "of this kind of leaving, other questions held equal. **On its own**: the simple link with leaving, "
               "-1..1; negative = people answering higher are less likely to be considering leaving. "
               "Category questions (e.g. telework schedule) have no single odds value.")

    # --- One question across the years ----------------------------------------------------------------------
    trends = out["trends"]
    if trends is not None and not trends.empty:
        st.subheader("One question across the years")
        g = trends.groupby("key").agg(text=("text", "last"), years=("year", "nunique"),
                                      mean=("importance_overall", "mean"))
        g = g[g["years"] >= 2].sort_values("mean", ascending=False)
        if len(g):
            pick = st.selectbox("Question (matched across years by exact wording; most important first)",
                                g.index, format_func=lambda k: g.at[k, "text"])
            t = trends[trends["key"] == pick].set_index("year").sort_index()
            df = pd.DataFrame({"All answers": 100 * t["importance_overall"]} |
                              {core.SHORT[k]: 100 * t[f"importance_{k}"] for k in TYPE_KEYS[1:]})
            df.index = df.index.astype(str)
            st.line_chart(df, color=[COLORS[k] for k in TYPE_KEYS])
            st.caption("Share of importance (%) per year. Shares are relative to the other questions asked that year, "
                       "so a new similar question can lower a share without the real link changing.")


# =====================================================================================================
# PAGE: TEAM RISK CHECK  (upload -> risk by unit, what is different, what-if)
# =====================================================================================================
def page_team(out):
    st.title("Team risk check")
    st.caption("Estimates for groups of respondents, never for individuals. Groups smaller than the minimum size "
               "are hidden. Based on links seen in FEVS answers, not proven causes.")

    bundles = core.find_bundles(MODELS_DIR)
    if not bundles:
        st.info(f"No saved models in `{MODELS_DIR}/`. Run `python export_models.py` first.")
        return

    # --- 1. Model and data -------------------------------------------------------------------------------
    years = list(bundles)
    c1, c2 = st.columns([1, 3])
    year = c1.selectbox("Model (FEVS year)", years, index=len(years) - 1)
    b = get_bundle(bundles[year])
    demo_path = os.path.join(MODELS_DIR, f"demo_survey_{year}.csv")
    sources = ["Upload a survey file"] + (["Demo data (real FEVS answers, made-up units)"]
                                          if os.path.exists(demo_path) else [])
    source = c2.radio("Data", sources, horizontal=True, index=len(sources) - 1)

    with st.expander("Survey file format (download a template and question list)"):
        st.markdown(f"One row per respondent. Columns: the **{year} FEVS question codes** (same wording and answer "
                    "scales), plus any grouping column such as `unit`. Blank or `X` = no answer.")
        d1, d2 = st.columns(2)
        d1.download_button("Template (CSV)", core.template_csv(b), f"survey_template_{year}.csv", "text/csv")
        d2.download_button("Question list (CSV)", core.dictionary_csv(b), f"questions_{year}.csv", "text/csv")

    if source.startswith("Upload"):
        f = st.file_uploader("Survey answers (CSV)", type="csv")
        if f is None:
            st.info("Upload a file, or choose the demo data above.")
            return
        df = pd.read_csv(f, low_memory=False)
    else:
        df = read_csv(demo_path)

    # --- 2. Settings: grouping, weights, minimum group size -----------------------------------------------
    qcols = set(core.question_columns(b))
    other_cols = [c for c in df.columns if c not in qcols and c != b["target"]]
    c1, c2, c3 = st.columns(3)
    group_opts = ["(whole file)"] + other_cols
    group_col = c1.selectbox("Group by", group_opts, index=group_opts.index("unit") if "unit" in group_opts else 0)
    numeric_cols = [c for c in other_cols if pd.api.types.is_numeric_dtype(df[c])]
    weight_col = c2.selectbox("Survey weights (optional)", ["(none)"] + numeric_cols)
    min_n = c3.slider("Hide groups smaller than", 5, 50, DEFAULT_MIN_GROUP)

    # --- 3. Prepare and score -----------------------------------------------------------------------------
    X, keep, rep = core.prepare_upload(df, b)
    st.caption(f"{rep['rows_used']:,} of {rep['rows']:,} respondents used "
               f"(at least half of the scale questions answered).")
    if rep["missing"]:
        msg = f"{len(rep['missing'])} of {rep['n_questions']} model questions are not in the file; they were " \
              f"filled with the workforce average, which makes estimates less sharp."
        if rep["important_missing"]:
            msg += f" Missing among the 10 most important: {', '.join(rep['important_missing'])}."
        st.warning(msg)
    if rep["rows_used"] == 0:
        st.error("No usable respondents: check that the columns use the FEVS question codes.")
        return

    Xk, dfk = X[keep], df[keep]
    w = (pd.to_numeric(dfk[weight_col], errors="coerce").fillna(0).clip(lower=0).to_numpy()
         if weight_col != "(none)" else np.ones(len(dfk)))
    if w.sum() <= 0:
        st.error("The weight column has no positive values.")
        return
    groups = dfk[group_col].to_numpy() if group_col != "(whole file)" else np.array(["All respondents"] * len(dfk))
    P = core.predict(b, Xk)
    actual = dfk[b["target"]].to_numpy() if b["target"] in dfk.columns else None
    table = core.group_table(P, groups, w, min_n, b["workforce_pred"], actual, b["coding"])
    visible = table.loc[~table["hidden"], "group"].tolist()
    wf = {"any": 100 * (1 - b["workforce_pred"][0]), "other": 100 * b["workforce_pred"][1],
          "fedjob": 100 * b["workforce_pred"][2], "outside": 100 * b["workforce_pred"][3]}

    tab1, tab2, tab3 = st.tabs(["Risk by group", "What's different in a group", "What-if"])

    # --- Tab 1: expected leaving per group ------------------------------------------------------------------
    with tab1:
        overall = core.shares(P, w)
        for col, key in zip(st.columns(4), TYPE_KEYS):
            col.metric(f"{core.SHORT[key]}: whole file", pct(overall[key]),
                       f"{overall[key] - wf[key]:+.1f} pts vs FEVS {year}", delta_color="inverse")
        show = pd.DataFrame({
            "Group": table["group"], "Respondents": table["respondents"],
            "Considering leaving": table.get("pred_any"), "Other reason": table.get("pred_other"),
            "Another federal job": table.get("pred_fedjob"), "Outside government": table.get("pred_outside"),
            "vs FEVS average": table.get("vs_workforce"),
        })
        if "actual_any" in table:
            show["Actually said yes"] = table["actual_any"]
        show["Note"] = np.where(table["hidden"], f"hidden: fewer than {min_n} respondents", "")
        pct_cfg = st.column_config.NumberColumn(format="%.1f%%")
        config = {
            "Considering leaving": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=100.0),
            "Other reason": pct_cfg, "Another federal job": pct_cfg, "Outside government": pct_cfg,
            "vs FEVS average": st.column_config.NumberColumn(format="%.2f×"),
        }
        if "Actually said yes" in show:
            config["Actually said yes"] = pct_cfg
        st.dataframe(show, hide_index=True, use_container_width=True, column_config=config)
        st.caption("Expected share of each group considering leaving in the next year, from the model. "
                   f"'vs FEVS average' compares with all {year} FEVS respondents (1.20× = 20% above average). "
                   + ("'Actually said yes' is the true answer in the file, to check the estimates." if
                      "actual_any" in table else ""))
        if visible:
            chart = table.loc[~table["hidden"]].set_index("group")[["pred_any"]].rename(
                columns={"pred_any": "Considering leaving (%)"})
            st.bar_chart(chart, color=COLORS["any"])
        st.download_button("Download group table (CSV)", show.to_csv(index=False), f"group_risk_{year}.csv", "text/csv")

    # --- Tab 2: what is different about one group ----------------------------------------------------------
    with tab2:
        if not visible:
            st.info("No group is large enough to show.")
        else:
            g = st.selectbox("Group", visible, key="drill_group")
            m = groups == g
            gs = core.shares(P[m], w[m])
            for col, key in zip(st.columns(4), TYPE_KEYS):
                col.metric(core.SHORT[key], pct(gs[key]), f"{gs[key] - wf[key]:+.1f} pts vs FEVS {year}",
                           delta_color="inverse")
            gaps = core.driver_gaps(b, Xk, m, w, top_k=15)
            if len(gaps):
                st.dataframe(pd.DataFrame({
                    "Question": gaps["question"].where(gaps["question"].astype(bool), gaps["item"]),
                    "Group average": gaps["group_avg"], "FEVS average": gaps["workforce_avg"],
                    "Difference": gaps["difference"], "Effect on odds of leaving": gaps["odds_effect"],
                    "Importance": gaps["importance"],
                }), hide_index=True, use_container_width=True, column_config={
                    "Question": st.column_config.TextColumn(width="large"),
                    "Group average": st.column_config.NumberColumn(format="%.2f"),
                    "FEVS average": st.column_config.NumberColumn(format="%.2f"),
                    "Difference": st.column_config.NumberColumn(format="%+.2f"),
                    "Effect on odds of leaving": st.column_config.NumberColumn(format="%.2f×"),
                    "Importance": st.column_config.NumberColumn("Share of importance", format="%.1f%%"),
                })
                top = gaps[gaps["odds_effect"] > 1.02].head(3)
                if len(top):
                    st.markdown("**Biggest risk-raising differences:** " + "; ".join(
                        f"{(r.question or r.item)[:70]} ({r.difference:+.2f} points, "
                        f"odds ×{r.odds_effect:.2f})" for r in top.itertuples()))
                st.caption("The 15 most important scale questions. 'Effect on odds' is how much this group's "
                           "difference from the FEVS average moves the odds of considering leaving, other questions "
                           "held equal: above 1 raises it, below 1 lowers it.")

    # --- Tab 3: what-if --------------------------------------------------------------------------------------
    with tab3:
        scope_opts = ["All respondents in the file"] + visible
        scope = st.selectbox("Apply to", scope_opts, key="whatif_scope")
        m = np.ones(len(groups), bool) if scope == scope_opts[0] else (groups == scope)
        if m.sum() < min_n:
            st.info("Too few respondents for a what-if.")
            return
        q = b["questions"]
        cand = q[(q["type"] == "scale") & q["OR_any"].notna()].head(15)
        labels = {r.item: (r.text or r.item) for r in cand.itertuples()}
        picked = st.multiselect("Questions to change (up to 3)", list(labels), default=list(labels)[:1],
                                format_func=lambda i: labels[i][:110], max_selections=3)
        shifts = {}
        for item in picked:
            shifts[item] = st.slider(f"Change in average answer: {labels[item][:90]}", -1.0, 1.0, 0.5, 0.25,
                                     key=f"shift_{item}")
        base, scen = core.what_if(b, Xk, m, w, shifts)
        for col, key in zip(st.columns(4), TYPE_KEYS):
            col.metric(core.SHORT[key], pct(scen[key]), f"{scen[key] - base[key]:+.1f} pts", delta_color="inverse")
        st.caption("Predicted share considering leaving if everyone in the group answered these questions that many "
                   "points higher (or lower), within the 1-5 range. It shows the size of the link in the data, not a "
                   "guaranteed effect of any action.")


# =====================================================================================================
# PAGE: MODEL QUALITY
# =====================================================================================================
def page_quality(out):
    st.title("How good is the model?")
    s = out["summary"]
    if s is None:
        st.info(f"No results yet. Run `python fevs_logistic_regression.py` so that `{OUT_DIR}/` exists.")
        return

    def ci(col):
        return [f"{s.at[y, col]:.3f} [{s.at[y, col + '_lo']:.3f}, {s.at[y, col + '_hi']:.3f}]" for y in s.index]

    st.dataframe(pd.DataFrame({
        "Year": s.index.astype(str), "AUC any leaving": ci("AUC_any"), "AUC other": ci("AUC_other"),
        "AUC fed job": ci("AUC_fedjob"), "AUC outside": ci("AUC_outside"), "Pseudo-R²": ci("pseudo_R2"),
        "Calibration error (pts)": (100 * s["calibration_error_any"]).round(1).to_numpy(),
    }), hide_index=True, use_container_width=True)
    st.caption("AUC: chance of ranking a person considering leaving above one who isn't (0.5 = coin flip). "
               "Brackets: 95% interval. Calibration error: average gap between predicted and actual share, in points.")

    if out["confusion"]:
        st.subheader("Who is predicted as what (test set)")
        c1, c2 = st.columns([1, 3])
        years = list(out["confusion"])
        year = c1.selectbox("Year", years, index=len(years) - 1, key="cm_year")
        rules = {"prior_corrected": "Prior-corrected (fair to rare answers)", "argmax": "Most likely answer"}
        avail = [r for r in rules if r in out["confusion"][year]]
        rule = c2.radio("Decision rule", avail, format_func=rules.get, horizontal=True)
        cm = out["confusion"][year][rule]
        st.dataframe(cm.style.format("{:.0%}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                     use_container_width=True)
        st.caption("Rows = true answer, columns = predicted answer; each row adds up to 100%.")

    for name, title in [("calibration_by_year", "Calibration"), ("auc_by_year", "AUC with 95% intervals"),
                        ("fit_by_year", "Pseudo-R² and balanced accuracy")]:
        if name in out["images"]:
            with st.expander(title):
                st.image(out["images"][name])


# =====================================================================================================
# PAGE: ABOUT & PRIVACY
# =====================================================================================================
def page_about(out):
    st.title("About this prototype")
    st.markdown("""
**What it does.** A logistic regression, trained separately on each year of the Federal Employee Viewpoint Survey
(FEVS, public release data), estimates how likely a respondent is to be considering leaving their organization in
the next year, and why: another federal job, a job outside government, or another reason (e.g. retirement).

**How to read it.**
- Estimates are averages for **groups**. The model ranks people correctly about 78% of the time, which is useful
  for groups and far too uncertain for judging any one person.
- The questions with the most weight are broad ones (job satisfaction, pay satisfaction, recommending the
  organization). They show *who* is unhappy more than *why*.
- Links in the data are not proven causes. Use the results to decide where to listen and look, not as a verdict.

**Guardrails built in.**
- No individual scores are shown or downloadable; groups below the minimum size are hidden.
- Uploaded files stay in this session and are not saved.
- Pulse surveys must use the FEVS wording and answer scales for the estimates to be meaningful.

**Intent is not departure.** The model predicts what people *say* about leaving. Many who consider it stay.
""")


# =====================================================================================================
# NAVIGATION
# =====================================================================================================
PAGES = {"Overview": page_overview, "What drives leaving": page_drivers, "Team risk check": page_team,
         "Model quality": page_quality, "About & privacy": page_about}

st.sidebar.title("FEVS retention insights")
st.sidebar.caption("Prototype for HR")
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page](get_outputs())
