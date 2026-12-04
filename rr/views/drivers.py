"""Drivers: which survey questions the model relies on, government-wide, by kind of leaving and over the years."""
import altair as alt
import pandas as pd
import streamlit as st

from rr import data, ui

KEYS = {"overall": "importance_overall", "outside": "importance_outside", "fedjob": "importance_fedjob",
        "other": "importance_other"}
NAMES = {"overall": "All leaving", "outside": "Leave government", "fedjob": "Another federal job",
         "other": "Other reasons"}


def render():
    out = data.outputs()
    qs = out["questions"]
    ui.page_header("Drivers · government-wide", "What goes with leaving intention",
                   "Which survey questions the model relies on most, for each kind of leaving. "
                   "Computed on all FEVS respondents of each year by the team's analysis script.")
    if not qs:
        st.info("No analysis outputs found in logit_by_year_out/. Run fevs_logistic_regression.py first.")
        return

    years = list(qs)
    c1, c2, c3 = st.columns([1, 2.4, 1])
    year = c1.selectbox("Survey year", years, index=len(years) - 1)
    key = c2.radio("Kind of leaving", list(KEYS), format_func=NAMES.get, horizontal=True)
    n = c3.selectbox("Questions shown", [8, 12, 20], index=1)

    q = qs[year].sort_values(KEYS[key], ascending=False).head(n).copy()
    q["label"] = [f"{i} · {data.short_q(t, 70)}" if "_" not in i else
                  f"{i} · Poor performers in my unit: option {i.split('_')[1]} (tick box)"
                  for i, t in zip(q["item"], q["text"].fillna(""))]
    q["share"] = 100 * q[KEYS[key]]
    flag = q["item"].isin(data.OUTCOME_LIKE) if year == data.YEAR else False
    q["kind"] = pd.Series(flag, index=q.index).map({True: "Close to the outcome", False: "Workplace experience"})

    ui.section(f"Share of the model's reliance, {NAMES[key].lower()}, {year}", ["pattern"],
               "All questions together add up to 100%. Grey bars mark questions that are close to the outcome "
               "itself (job and organization satisfaction, recommending the organization): they show who is "
               "unhappy more than why.")
    chart = alt.Chart(q).mark_bar(height=16).encode(
        y=alt.Y("label:N", sort=q["label"].tolist(), title=None, axis=alt.Axis(labelLimit=520, ticks=False,
                                                                              domain=False)),
        x=alt.X("share:Q", title="% of the model's reliance"),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["Workplace experience", "Close to the outcome"],
                                                  range=[ui.ACCENT, "#B7BDCB"]), title=None),
        tooltip=["item", "text", alt.Tooltip("share:Q", format=".1f", title="%")],
    )
    text = chart.mark_text(align="left", dx=4, color=ui.MUTED, fontSize=11).encode(
        text=alt.Text("share:Q", format=".1f"), color=alt.value(ui.MUTED))
    st.altair_chart((chart + text).properties(height=26 * len(q) + 40), use_container_width=True)

    # --- One question across the years -------------------------------------------------------------------
    trends = out["trends"]
    if trends is None or trends.empty:
        return
    ui.section("One question across the years", ["pattern"],
               "Questions are matched across years by exact wording. Shares are relative to the other questions "
               "asked that year, so a new similar question can lower a share without the real link changing.")
    g = trends.groupby("key").agg(text=("text", "last"), years=("year", "nunique"),
                                  mean=("importance_overall", "mean"))
    g = g[g["years"] >= 3].sort_values("mean", ascending=False)
    pick = st.selectbox("Question", g.index, format_func=lambda k: g.at[k, "text"], index=min(1, len(g) - 1))
    t = trends[trends["key"] == pick].sort_values("year")
    long = pd.concat([pd.DataFrame({"year": t["year"].astype(str), "kind": NAMES[k],
                                    "share": 100 * t[f"importance_{k}"]}) for k in KEYS])
    order = [NAMES[k] for k in KEYS]
    colors = [ui.INK, ui.DEST_COLORS["outside"], ui.DEST_COLORS["fedjob"], ui.DEST_COLORS["other"]]
    line = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("share:Q", title="% of the model's reliance"),
        color=alt.Color("kind:N", sort=order, scale=alt.Scale(domain=order, range=colors), title=None),
        tooltip=["year", "kind", alt.Tooltip("share:Q", format=".1f")])
    st.altair_chart(line.properties(height=300), use_container_width=True)
