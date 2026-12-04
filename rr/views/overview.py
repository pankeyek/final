"""Overview: where leaving intention is concentrated in one organization, and where to look first."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from rr import data, nav, ui


def render():
    d = data.dataset()
    org_list = data.orgs(d)
    if st.session_state.org not in org_list:
        st.session_state.org = org_list[0]

    head = st.container()
    # --- Controls ----------------------------------------------------------------------------------------
    c1, c2, _ = st.columns([2.2, 1.6, 2])
    st.session_state.org = c1.selectbox("Organization", org_list, index=org_list.index(st.session_state.org))
    kinds = ["any", "outside", "fedjob"]
    st.session_state.rank_by = c2.selectbox("Rank units by", kinds, index=kinds.index(st.session_state.rank_by)
                                            if st.session_state.rank_by in kinds else 0,
                                            format_func=lambda k: data.SHORT[k])
    org, kind = st.session_state.org, st.session_state.rank_by

    om = data.org_mask(d, org)
    est, rep = data.est_shares(d, om), data.rep_shares(d, om)
    gov = data.gov_reported()
    n = int(om.sum())

    with head:
        ui.page_header("Overview", "Where to look first",
                       meta=f"<b>{ui.esc(org)}</b> · {n:,} respondents · {ui.esc(d['name'])}")

    # --- Organization summary: one aligned table instead of a card grid ------------------------------------
    ui.section("Leaving intention in this organization", ["reported", "estimated"],
               "Reported is what employees answered to the leaving question. Estimated is what the model infers "
               "from their workplace answers alone, without seeing that question.")
    rows = []
    for k in data.ORDER:
        r_val = rep[k] if rep else np.nan
        rows.append([data.LABEL[k], ui.pct(r_val), ui.pct(est[k]), ui.pct(gov[k]),
                     ui.pts(r_val - gov[k]) if rep else ui.pts(est[k] - gov[k])])
    ui.table(["", ui.tag("reported"), ui.tag("estimated"),
              "Government-wide", ("Reported" if rep else "Estimated") + " vs gov-wide (pts)"], rows, emph_rows=[0])
    if rep is None:
        st.caption("The leaving question is not in this file (or hidden), so only estimates are shown; "
                   "the last column compares the estimate.")

    # --- Units ----------------------------------------------------------------------------------------------
    t = data.unit_table(d, org, kind)
    shown = t[~t["hidden"]].copy()
    hidden = t[t["hidden"]]
    if shown.empty:
        st.info("No unit in this organization reaches the minimum group size. Change it in Data & Privacy.")
        return

    top = shown.sort_values(f"est_{kind}", ascending=False).iloc[0]
    start = (f"<b>{ui.esc(top['unit'])}</b> has the highest estimated share "
             f"{'considering leaving' if kind == 'any' else data.LABEL[kind].lower()} "
             f"({ui.pct(top[f'est_{kind}'])}, government-wide {ui.pct(data.gov_estimated()[kind])}).")
    if isinstance(top.get("main_question"), str):
        start += (f" Its largest risk-related difference: <b>{ui.esc(top['main_question'])}</b> "
                  f"({top['main_diff']:+.2f} points on a 1–5 scale).")
    st.markdown(f'<div class="rr-start"><div class="k">Start here</div><div class="v">{start}</div></div>',
                unsafe_allow_html=True)

    ui.section("Units ranked by " + data.SHORT[kind].lower(), ["estimated", "reported"],
               "Bars: estimated share considering leaving, split by where people would go. "
               "Black tick: share who reported it. Dashed line: government-wide estimate.")
    _unit_chart(shown, kind)

    ui.section("Unit list", ["estimated", "pattern"],
               "Select a unit to open its detail. Risk tier compares the unit's estimate with the "
               "government-wide estimate: High is 2 or more points above, Low 2 or more below (provisional cut-offs).")
    table = pd.DataFrame({
        "Unit": shown["unit"],
        "Respondents": shown["n"],
        "Risk tier": shown["tier"],
        "Estimated": shown[f"est_{kind}"],
        "Reported": shown[f"rep_{kind}"],
        "Main difference": shown.get("main_question", pd.Series(index=shown.index, dtype=object))
        .fillna("No risk-raising gap among key questions").map(lambda s: data.short_q(s, 70)),
    })
    ev = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                      selection_mode="single-row", key="unit_pick",
                      column_config={
                          "Unit": st.column_config.TextColumn(width="medium"),
                          "Respondents": st.column_config.NumberColumn(format="%d", width="small"),
                          "Risk tier": st.column_config.TextColumn(width="small"),
                          "Estimated": st.column_config.NumberColumn(format="%.1f%%", width="small"),
                          "Reported": st.column_config.NumberColumn(format="%.1f%%", width="small"),
                          "Main difference": st.column_config.TextColumn(width="large"),
                      })
    if len(hidden):
        st.caption(f"Not shown: {len(hidden)} unit(s) with fewer than {st.session_state.min_n} respondents "
                   f"({', '.join(hidden['unit'].astype(str))}).")

    picked = ev.selection.rows if ev and ev.selection else []
    default = shown.iloc[picked[0]]["unit"] if picked else top["unit"]
    c1, c2 = st.columns([3, 1])
    c1.markdown(f'<div class="rr-meta" style="padding-top:0.55rem">Selected: <b>{ui.esc(default)}</b></div>',
                unsafe_allow_html=True)
    if c2.button("Open unit detail →", type="primary", use_container_width=True):
        st.session_state.unit = default
        st.switch_page(nav.PAGES["unit"])


def _unit_chart(shown, kind):
    order = shown.sort_values(f"est_{kind}", ascending=False)["unit"].tolist()
    dests = ["outside", "fedjob", "other"] if kind == "any" else [kind]
    long = pd.DataFrame([{"unit": r.unit, "dest": data.SHORT[k], "rank": dests.index(k),
                          "value": getattr(r, f"est_{k}")} for r in shown.itertuples() for k in dests])
    dest_order = [data.SHORT[k] for k in dests]
    colors = [ui.DEST_COLORS[k] for k in dests]
    xmax = float(shown[f"est_{kind}"].max())
    if shown[f"rep_{kind}"].notna().any():
        xmax = max(xmax, float(shown[f"rep_{kind}"].max()))
    y = alt.Y("unit:N", sort=order, title=None, axis=alt.Axis(labelLimit=330, ticks=False, domain=False))
    bars = alt.Chart(long).mark_bar(height=16).encode(
        y=y,
        x=alt.X("value:Q", stack="zero", title="% of respondents", scale=alt.Scale(domain=[0, xmax * 1.12])),
        color=alt.Color("dest:N", sort=dest_order, scale=alt.Scale(domain=dest_order, range=colors), title=None),
        order=alt.Order("rank:Q"),
        tooltip=["unit", "dest", alt.Tooltip("value:Q", format=".1f", title="estimated %")],
    )
    layers = [bars]
    rep = shown[["unit", f"rep_{kind}"]].rename(columns={f"rep_{kind}": "r"}).dropna()
    if len(rep):
        layers.append(alt.Chart(rep).mark_tick(color=ui.INK, thickness=2, size=22).encode(
            y=alt.Y("unit:N", sort=order), x="r:Q",
            tooltip=["unit", alt.Tooltip("r:Q", format=".1f", title="reported %")]))
    layers.append(alt.Chart(pd.DataFrame({"x": [data.gov_estimated()[kind]]})).mark_rule(
        color=ui.MUTED, strokeDash=[4, 3]).encode(x="x:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=max(160, 36 * len(order))), use_container_width=True)
