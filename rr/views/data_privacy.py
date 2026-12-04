"""Data & Privacy: choose or upload a file, check it, set the guardrails, and read how to interpret results."""
import pandas as pd
import streamlit as st

import hr_core as core
from rr import data, ui


def render():
    b = data.bundle()
    ui.page_header("Data & privacy", "Survey data and guardrails",
                   "Load the survey file, check what the model can use, and set the rules that protect "
                   "respondents.")

    # --- 1. Data source ------------------------------------------------------------------------------------
    ui.section("Survey file")
    src = st.radio("Source", ["demo", "upload"], horizontal=True,
                   index=0 if st.session_state.source == "demo" else 1,
                   format_func=lambda s: {"demo": data.DEMO_LABEL, "upload": "Upload a CSV"}[s])
    st.session_state.source = src
    if src == "upload":
        f = st.file_uploader("Survey answers (CSV, one row per respondent, FEVS 2024 question codes)", type="csv")
        if f is not None:
            st.session_state.upload_bytes = f.getvalue()
            st.session_state.upload_name = f.name
        if not st.session_state.upload_bytes:
            st.info("Upload a file to continue, or switch back to the demo data.")
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Template (CSV)", core.template_csv(b), "survey_template_2024.csv", "text/csv",
                       use_container_width=True)
    c2.download_button("Question list (CSV)", core.dictionary_csv(b), "questions_2024.csv", "text/csv",
                       use_container_width=True)
    st.markdown('<p class="rr-note">Columns: the 2024 FEVS question codes (blank or X = no answer), plus '
                '<code>unit</code> and optionally <code>agency</code> and <code>POSTWT</code> (survey weight). '
                'The demo file holds only the 20% of 2024 respondents the model was tested on, with their real '
                'department and sub-agency.</p>', unsafe_allow_html=True)

    if src == "upload" and not st.session_state.upload_bytes:
        return
    d = data.dataset()
    rep = d["report"]

    # --- 2. Automatic check -----------------------------------------------------------------------------------
    ui.section("Automatic check")
    meta_cols = list(d["meta"].columns)
    rows = [["Respondents in file", f"{rep['rows']:,}"],
            ["Respondents used", f"{rep['rows_used']:,} (answered at least half of the scale questions)"],
            ["Model questions found", f"{rep['n_questions'] - len(rep['missing'])} of {rep['n_questions']}"],
            ["Leaving question (DLEAVING)",
             ("present, hidden for the short-survey simulation" if st.session_state.hide_reported else "present")
             if d["has_reported"] else "not in file: estimates only"],
            ["Survey weights", "POSTWT used" if d["weighted"] else "none: every respondent counts equally"]]
    ui.table(["", ""], rows)
    if rep["missing"]:
        st.warning(f"Missing questions were filled with the workforce average, which makes estimates less sharp: "
                   f"{', '.join(rep['missing'][:20])}{'…' if len(rep['missing']) > 20 else ''}")
    if d["missing"]:
        mis = pd.Series(d["missing"]).sort_values(ascending=False).head(5)
        st.caption("Most often unanswered (blank or 'Do not know', treated as missing, not as a score): " +
                   "; ".join(f"{k} {100 * v:.0f}%" for k, v in mis.items()))

    # --- 3. Settings -------------------------------------------------------------------------------------------
    ui.section("Grouping and guardrails")
    c1, c2, c3 = st.columns(3)
    opts = ["(none)"] + meta_cols
    st.session_state.org_col = c1.selectbox("Organization column", opts,
                                            index=opts.index(st.session_state.org_col)
                                            if st.session_state.org_col in opts else 0)
    st.session_state.group_col = c2.selectbox("Unit column", opts,
                                              index=opts.index(st.session_state.group_col)
                                              if st.session_state.group_col in opts else 0)
    st.session_state.min_n = c3.select_slider("Hide units smaller than", [30, 50, 100, 250, 500],
                                              value=st.session_state.min_n)
    c1, c2 = st.columns(2)
    st.session_state.hide_reported = c1.toggle(
        "Hide the leaving question (simulate a short survey)", value=st.session_state.hide_reported,
        help="Shows what HR would see from a pulse survey without the leaving question: estimates only.")
    st.session_state.show_outcome_like = c2.toggle(
        "Include questions close to the outcome in unit comparisons", value=st.session_state.show_outcome_like,
        help="Job satisfaction (Q70), organization satisfaction (Q72), recommending the organization (Q46).")

    # --- 4. Rules ---------------------------------------------------------------------------------------------
    ui.section("How to read the results")
    st.markdown("""
<div class="rr-note" style="max-width:80ch">
<p><b>Groups only.</b> No individual is scored, named or exported. Units below the minimum size are hidden.
The default of 100 respondents is provisional until the team's unit-level validation is finished; OPM's public
file itself only names sub-agencies with at least 500 respondents.</p>
<p><b>Uploads stay in this session.</b> Files are not saved.</p>
<p><b>Intention is not departure.</b> The survey asks whether people are considering leaving; many who consider it
stay. Moving to another federal job is not leaving government.</p>
<p><b>Associations, not causes.</b> A question that goes with leaving shows where to look and listen, not what
will work. Suggested follow-ups are written by the team per question topic.</p>
<p><b>Questions changed in 2024.</b> OPM removed Q73–Q85 from the public file, so the model uses the remaining
2024 questions; uploads must use the same wording and answer scales.</p>
</div>""", unsafe_allow_html=True)
