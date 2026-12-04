"""
Retention Radar: FEVS retention insights for agency HR (Streamlit prototype).

Main journey      Overview (where to look first) -> Unit detail (what is different, what-if, follow-up)
Supporting        Drivers (government-wide) · Model trust · Data & privacy

Needs, in this folder:
    models/fevs_model_2024.joblib     written by export_models.py (the team's trained model)
    models/demo_units_2024.csv        written by build_demo_units.py (held-out respondents, real units)
    logit_by_year_out/                written by fevs_logistic_regression.py (drivers, model quality)

Run:  streamlit run app.py
The previous interface is kept as app_v1_legacy.py.
"""
import streamlit as st

st.set_page_config(page_title="Retention Radar", page_icon="◎", layout="wide")

from rr import data, nav, ui                                   # noqa: E402
from rr.views import data_privacy, drivers, overview, trust, unit   # noqa: E402

ui.inject_css()
data.init_state()

nav.PAGES.update({
    "overview": st.Page(overview.render, title="Overview", url_path="overview", default=True),
    "unit": st.Page(unit.render, title="Unit detail", url_path="unit"),
    "drivers": st.Page(drivers.render, title="Drivers", url_path="drivers"),
    "trust": st.Page(trust.render, title="Model trust", url_path="model-trust"),
    "data": st.Page(data_privacy.render, title="Data & privacy", url_path="data"),
})
page = st.navigation({
    "Retention Radar": [nav.PAGES["overview"], nav.PAGES["unit"]],
    "Supporting": [nav.PAGES["drivers"], nav.PAGES["trust"], nav.PAGES["data"]],
})

with st.sidebar:
    d = data.dataset()
    hidden = " · leaving question hidden" if st.session_state.hide_reported else ""
    st.markdown(f'<div class="rr-side"><b>Data</b><br>{ui.esc(d["name"])}<br>'
                f'{len(d["meta"]):,} respondents · FEVS {data.YEAR} model{hidden}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="rr-side" style="margin-top:0.8rem">Groups only, never individuals. Units under '
                f'{st.session_state.min_n} respondents are hidden.</div>', unsafe_allow_html=True)

page.run()
