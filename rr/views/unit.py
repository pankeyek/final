"""Unit detail: one unit's leaving intention, what is different about it, what-if, and follow-up."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import hr_core as core
from rr import data, followup, ui


def render():
    d = data.dataset()
    org_list = data.orgs(d)
    if st.session_state.org not in org_list:
        st.session_state.org = org_list[0]

    head = st.container()
    c1, c2, c3 = st.columns([2, 2.4, 1.4])
    st.session_state.org = c1.selectbox("Organization", org_list, index=org_list.index(st.session_state.org))
    org = st.session_state.org
    t = data.unit_table(d, org)
    units = t.loc[~t["hidden"], "unit"].tolist()
    if not units:
        st.info("No unit in this organization reaches the minimum group size.")
        return
    if st.session_state.unit not in units:
        st.session_state.unit = units[0]
    st.session_state.unit = c2.selectbox("Unit", units, index=units.index(st.session_state.unit))
    kinds = ["any", "outside", "fedjob"]
    kind = c3.selectbox("Focus", kinds, format_func=lambda k: data.SHORT[k], key="unit_focus")
    unit = st.session_state.unit

    om = data.org_mask(d, org)
    m = om & (data.groups_of(d) == unit)
    row = t[t["unit"] == unit].iloc[0]
    est, rep = data.est_shares(d, m), data.rep_shares(d, m)
    org_est = data.est_shares(d, om)
    gov = data.gov_reported()

    with head:
        ui.page_header(f"Unit detail · {org}", unit,
                       meta=f"<b>{int(m.sum()):,}</b> respondents · risk tier <b>{row['tier']}</b> "
                            f"(estimated vs government-wide) · {ui.esc(d['name'])}")

    # --- 1. Leaving intention -------------------------------------------------------------------------------
    ui.section("Leaving intention", ["reported", "estimated"],
               "The estimate uses only workplace answers. Where both exist, a close match means the model "
               "describes this unit well; it can then also be used for short surveys that leave the leaving "
               "question out.")
    vmax = max(50.0, max(est.values()))
    rows = []
    for k in data.ORDER:
        rows.append([data.LABEL[k],
                     ui.bar(est[k], vmax, ui.ACCENT if k == "any" else ui.DEST_COLORS[k]) + ui.pct(est[k]),
                     ui.pct(rep[k]) if rep else "–", ui.pct(org_est[k]), ui.pct(gov[k])])
    ui.table(["", f"This unit {ui.tag('estimated')}", f"This unit {ui.tag('reported')}",
              f"Organization {ui.tag('estimated')}", f"Government-wide {ui.tag('reported')}"], rows, emph_rows=[0])

    # --- 2. What is different here ---------------------------------------------------------------------------
    gaps = data.driver_gaps(d, m, kind, st.session_state.show_outcome_like, top_k=12)
    ui.section("What is different here", ["pattern"],
               f"The most important questions for <b>{data.SHORT[kind].lower()}</b>, comparing this unit's average "
               "answer (1–5) with the government-wide average. <i>Odds effect</i> is how much that difference "
               "goes with higher (above 1.00) or lower odds of leaving, other answers held equal. "
               "An association, not a cause.")
    if gaps.empty:
        st.info("No comparable questions in this file.")
    else:
        _gap_chart(gaps.head(8))
        rows = [[ui.esc(g.question), f"{g.group_avg:.2f}", f"{g.ref_avg:.2f}", ui.gap(g.difference),
                 f"{g.odds_effect:.2f}×"] for g in gaps.head(8).itertuples()]
        ui.table(["Question", "This unit", "Government-wide", "Difference", "Odds effect"], rows)

    # --- 3. What if ----------------------------------------------------------------------------------------
    ui.section("What if", ["estimated"],
               "Shift this unit's average answer on up to three questions and see the model's new estimate. "
               "It shows the size of the link in the data, not the guaranteed effect of an action.")
    cand = data.driver_items(kind, st.session_state.show_outcome_like, top_k=15)
    labels = {r.item: r.text for r in cand.itertuples()}
    risk_items = [i for i in gaps[gaps["odds_effect"] > 1.0]["item"] if i in labels] if len(gaps) else []
    default = (risk_items or list(labels))[:1]
    c1, c2 = st.columns([2.2, 1])
    picked = c1.multiselect("Questions", list(labels), default=default, max_selections=3,
                            format_func=lambda i: data.short_q(labels[i], 80), key=f"wi_{unit}_{kind}")
    shifts = {}
    with c2:
        for item in picked:
            shifts[item] = st.slider(f"{item}: change in average answer", -1.0, 1.0, 0.5, 0.25,
                                     key=f"wi_{unit}_{item}")
    base, scen = core.what_if(data.bundle(), d["X"], m, d["w"], shifts)
    rows = [[data.LABEL[k], ui.pct(base[k]), ui.pct(scen[k]), ui.pts(scen[k] - base[k])] for k in data.ORDER]
    ui.table(["", "Now · estimated", "Scenario · estimated", "Change (pts)"], rows, emph_rows=[0])

    # --- 4. Suggested follow-up -------------------------------------------------------------------------------
    ui.section("Suggested follow-up",
               note="For this unit's three largest risk-related differences. Suggestions are written by the team "
                    "for each question topic: they say where HR could look next, not what will work.")
    flagged = gaps[gaps["odds_effect"] > 1.02].head(3) if len(gaps) else gaps
    if flagged is None or flagged.empty:
        st.markdown('<p class="rr-note">No question stands out as raising the odds of leaving in this unit.</p>',
                    unsafe_allow_html=True)
    else:
        seen = set()
        for g in flagged.itertuples():
            key, topic = followup.topic_of(g.item)
            acts = "".join(f"<li>{ui.esc(a)}</li>" for a in topic["actions"]) if key not in seen else \
                "<li>See the suggestions above for this topic.</li>"
            seen.add(key)
            st.markdown(
                f'<div class="rr-follow"><div><div class="t">{ui.esc(topic["label"])}</div>'
                f'<div class="d">{ui.esc(data.short_q(g.question, 90))}<br>'
                f'{g.group_avg:.2f} vs {g.ref_avg:.2f} government-wide · odds effect {g.odds_effect:.2f}×</div></div>'
                f'<div class="a"><ul>{acts}</ul></div></div>', unsafe_allow_html=True)

    # --- 5. Summary for the supervisor --------------------------------------------------------------------------
    st.divider()
    st.download_button("Download unit summary (CSV)", _summary(unit, org, int(m.sum()), est, rep, gov, gaps),
                       f"retention_radar_{unit[:40].replace(' ', '_')}.csv", "text/csv")


def _gap_chart(g):
    g = g.copy()
    g["label"] = [f"{i} · {data.short_q(t, 48)}" for i, t in zip(g["item"], g["question"])]
    order = g["label"].tolist()
    long = pd.concat([
        pd.DataFrame({"label": g["label"], "who": "This unit", "avg": g["group_avg"]}),
        pd.DataFrame({"label": g["label"], "who": "Government-wide", "avg": g["ref_avg"]}),
    ])
    lo = float(min(g["group_avg"].min(), g["ref_avg"].min())) - 0.15
    hi = float(max(g["group_avg"].max(), g["ref_avg"].max())) + 0.15
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=420, ticks=False, domain=False))
    x = alt.X("avg:Q", title="Average answer (1 = most negative, 5 = most positive)", scale=alt.Scale(domain=[lo, hi]),
              axis=alt.Axis(tickCount=6, format=".1f"))
    line = alt.Chart(long).mark_line(color="#C9CED9", strokeWidth=2).encode(y=y, x=x, detail="label:N")
    pts_ = alt.Chart(long).mark_point(filled=True, size=90, opacity=1).encode(
        y=y, x=x,
        color=alt.Color("who:N", scale=alt.Scale(domain=["This unit", "Government-wide"],
                                                  range=[ui.ACCENT, "#A3AABB"]), title=None),
        tooltip=["label", "who", alt.Tooltip("avg:Q", format=".2f")])
    st.altair_chart(alt.layer(line, pts_).properties(height=34 * len(order) + 40), use_container_width=True)


def _summary(unit, org, n, est, rep, gov, gaps):
    rows = [{"section": "unit", "item": "", "measure": "name", "value": unit},
            {"section": "unit", "item": "", "measure": "organization", "value": org},
            {"section": "unit", "item": "", "measure": "respondents", "value": n}]
    for k in data.ORDER:
        rows.append({"section": "leaving", "item": data.LABEL[k], "measure": "estimated %", "value": round(est[k], 1)})
        if rep:
            rows.append({"section": "leaving", "item": data.LABEL[k], "measure": "reported %", "value": round(rep[k], 1)})
        rows.append({"section": "leaving", "item": data.LABEL[k], "measure": "government-wide reported %",
                     "value": round(gov[k], 1)})
    for g in gaps.head(8).itertuples() if len(gaps) else []:
        rows.append({"section": "difference", "item": f"{g.item} {g.question}", "measure": "unit avg vs gov avg",
                     "value": f"{g.group_avg:.2f} vs {g.ref_avg:.2f} (odds effect {g.odds_effect:.2f}x)"})
    rows.append({"section": "note", "item": "", "measure": "",
                 "value": "Associations in FEVS answers, not causes. Estimates are for groups, never individuals."})
    return pd.DataFrame(rows).to_csv(index=False)
