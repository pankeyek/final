"""Model trust: how well the model works, for individuals (test set) and at the unit level where HR uses it."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from rr import data, ui

AUC_NAMES = {"AUC_any": "Any leaving", "AUC_outside": "Leave government", "AUC_fedjob": "Another federal job",
             "AUC_other": "Other reasons"}


def render():
    out = data.outputs()
    s = out["summary"]
    b = data.bundle()
    m = b["metrics"]
    ui.page_header("Model trust", "How far the estimates can be trusted",
                   "A multinomial logistic regression trained on 80% of each year's FEVS respondents and tested on "
                   "the other 20%. HR uses it for units, so it is also checked unit by unit.")

    # --- 1. Unit level (the level HR uses) ------------------------------------------------------------------
    ui.section("Unit level: estimated vs reported", ["estimated", "reported"],
               "Each dot is one unit in the loaded file. Only held-out respondents are in the demo file, so the "
               "model never saw these answers. Points on the diagonal mean the estimate matches what employees "
               "reported.")
    d = data.dataset()
    if d["y"] is None:
        st.info("This check needs the leaving question in the file (and not hidden).")
    else:
        _unit_check(d)

    # --- 2. Individual level ---------------------------------------------------------------------------------
    ui.section(f"Individual level, {data.YEAR} test set", ["estimated"],
               "AUC: the chance that a person considering leaving is ranked above one who is not "
               "(0.5 = coin flip, 1 = perfect). Recall: share of people with that answer whom the model labels "
               "correctly, using the prior-corrected rule that is fair to rare answers.")
    cm = out["confusion"].get(data.YEAR, {}).get("prior_corrected")
    recall = {}
    if cm is not None:
        diag = np.diag(cm.to_numpy())
        recall = dict(zip(["no", "other", "fedjob", "outside"], diag))
    rows = [["Any leaving", f"{m['AUC_any']:.3f}", "–", f"{100 * m['capture_top_any']:.0f}%"],
            ["Leave government", f"{m['AUC_outside']:.3f}", ui.pct(100 * recall.get("outside", np.nan), 0),
             f"{100 * m['capture_top_outside']:.0f}%"],
            ["Another federal job", f"{m['AUC_fedjob']:.3f}", ui.pct(100 * recall.get("fedjob", np.nan), 0),
             f"{100 * m['capture_top_fedjob']:.0f}%"],
            ["Other reasons", f"{m['AUC_other']:.3f}", ui.pct(100 * recall.get("other", np.nan), 0),
             f"{100 * m['capture_top_other']:.0f}%"]]
    ui.table(["", "AUC", "Recall", "Found in the riskiest 10%"], rows)
    st.caption(f"Test set: {b['n_test']:,} respondents. 'Found in the riskiest 10%': share of all people with that "
               "answer who are among the 10% the model rates most at risk. Leaving for other reasons (including "
               "retirement) is the hardest to estimate.")

    c1, c2 = st.columns([1, 1.15])
    with c1:
        if cm is not None:
            st.markdown('<p class="rr-note"><b>Who is predicted as what</b> (rows: true answer, each row 100%)</p>',
                        unsafe_allow_html=True)
            _confusion(cm)
    with c2:
        if s is not None:
            st.markdown('<p class="rr-note"><b>AUC by year</b>, one model per year</p>', unsafe_allow_html=True)
            long = pd.concat([pd.DataFrame({"year": s.index.astype(str), "kind": n, "auc": s[c]})
                              for c, n in AUC_NAMES.items()])
            order = list(AUC_NAMES.values())
            colors = [ui.INK, ui.DEST_COLORS["outside"], ui.DEST_COLORS["fedjob"], ui.DEST_COLORS["other"]]
            ch = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("auc:Q", title="AUC", scale=alt.Scale(domain=[0.6, 0.85])),
                color=alt.Color("kind:N", sort=order, scale=alt.Scale(domain=order, range=colors), title=None,
                                legend=alt.Legend(columns=2, labelLimit=200)),
                tooltip=["year", "kind", alt.Tooltip("auc:Q", format=".3f")])
            st.altair_chart(ch.properties(height=290), use_container_width=True)

    if "calibration_by_year" in out["images"]:
        with st.expander("Calibration by year (from the analysis script)"):
            st.image(out["images"]["calibration_by_year"])


def _unit_check(d):
    groups = data.groups_of(d)
    org_col, _ = data.columns_for(d)
    orgs = d["meta"][org_col].astype(str).to_numpy() if org_col else np.array(["All"] * len(groups))
    rows = []
    for (o, g) in pd.unique(pd.Series(list(zip(orgs, groups)))):
        msk = (orgs == o) & (groups == g)
        n = int(msk.sum())
        if n < 30:
            continue
        e, r = data.est_shares(d, msk), data.rep_shares(d, msk)
        if r is None:
            continue
        rows.append({"org": o, "unit": g, "n": n, "est": e["any"], "rep": r["any"],
                     "est_out": e["outside"], "rep_out": r["outside"]})
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("Not enough respondents per unit for this check.")
        return
    t["err"] = t["est"] - t["rep"]
    t["err_out"] = t["est_out"] - t["rep_out"]
    lim = [min(t["est"].min(), t["rep"].min()) - 3, max(t["est"].max(), t["rep"].max()) + 3]

    c1, c2 = st.columns([1.2, 1])
    with c1:
        diag = alt.Chart(pd.DataFrame({"x": lim, "y": lim})).mark_line(color="#C9CED9", strokeDash=[4, 3]).encode(
            x="x:Q", y="y:Q")
        dots = alt.Chart(t).mark_circle(opacity=0.85, color=ui.ACCENT).encode(
            x=alt.X("rep:Q", title="Reported: % considering leaving", scale=alt.Scale(domain=lim)),
            y=alt.Y("est:Q", title="Estimated: % considering leaving", scale=alt.Scale(domain=lim)),
            size=alt.Size("n:Q", title="Respondents", scale=alt.Scale(range=[30, 400]), legend=None),
            tooltip=["org", "unit", "n", alt.Tooltip("rep:Q", format=".1f"), alt.Tooltip("est:Q", format=".1f")])
        st.altair_chart((diag + dots).properties(height=340), use_container_width=True)
    with c2:
        bins = [0, 250, 500, 1000, 10 ** 9]
        names = ["30–249", "250–499", "500–999", "1,000+"]
        t["size"] = pd.cut(t["n"], bins, labels=names, right=False)
        rows = []
        for name in names:
            s = t[t["size"] == name]
            if len(s):
                rows.append([name, f"{len(s)}", f"{s['err'].abs().mean():.1f}", f"{s['err'].abs().max():.1f}",
                             f"{s['err_out'].abs().mean():.1f}"])
        rows.append(["All units", f"{len(t)}", f"{t['err'].abs().mean():.1f}", f"{t['err'].abs().max():.1f}",
                     f"{t['err_out'].abs().mean():.1f}"])
        st.markdown('<p class="rr-note"><b>Gap between estimate and report</b>, in percentage points, '
                    'by unit size</p>', unsafe_allow_html=True)
        ui.table(["Respondents", "Units", "Avg gap", "Largest gap", "Avg gap · leave gov."], rows,
                 emph_rows=[len(rows) - 1])
        rho = t["est"].rank().corr(t["rep"].rank())
        st.caption(f"Rank agreement between estimated and reported unit shares (Spearman): {rho:.2f}. "
                   "Provisional: the team's full validation of the minimum group size is pending.")


def _confusion(cm):
    labels = ["No", "Other", "Fed job", "Outside"]
    v = cm.to_numpy()
    long = pd.DataFrame([{"true": labels[i], "pred": labels[j], "v": 100 * v[i, j]}
                         for i in range(4) for j in range(4)])
    base = alt.Chart(long).encode(
        x=alt.X("pred:N", sort=labels, title="Predicted", axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("true:N", sort=labels, title="True answer"))
    heat = base.mark_rect().encode(color=alt.Color("v:Q", scale=alt.Scale(range=["#FFFFFF", ui.ACCENT],
                                                                           domain=[0, 100]), legend=None))
    txt = base.mark_text(fontSize=13).encode(text=alt.Text("v:Q", format=".0f"),
                                             color=alt.condition("datum.v > 45", alt.value("#FFFFFF"),
                                                                 alt.value(ui.INK)))
    st.altair_chart((heat + txt).properties(height=250), use_container_width=True)
