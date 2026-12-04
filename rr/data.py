"""
Data layer of Retention Radar: which file is loaded, scoring it with the saved model, and the group summaries the
pages show. Model logic stays in hr_core.py (prepare_upload, predict, shares, what_if); nothing here changes how the
model scores anyone.
"""
import io
import os

import numpy as np
import pandas as pd
import streamlit as st

import hr_core as core

MODELS_DIR = "models"
OUT_DIR = "logit_by_year_out"
YEAR = 2024
DEMO_FILE = os.path.join(MODELS_DIR, f"demo_units_{YEAR}.csv")
DEMO_LABEL = "FEVS 2024, held-out respondents (4 departments)"

ORDER = ["any", "outside", "fedjob", "other"]
LABEL = {"any": "Considering leaving", "outside": "To leave government", "fedjob": "To another federal job",
         "other": "For other reasons"}
SHORT = {"any": "Any leaving", "outside": "Leave government", "fedjob": "Another federal job",
         "other": "Other reasons"}
OR_COL = {"any": "OR_any", "outside": "OR_outside", "fedjob": "OR_fedjob", "other": "OR_other"}
IMP_COL = {"any": "importance_overall", "outside": "importance_outside", "fedjob": "importance_fedjob",
           "other": "importance_other"}

OUTCOME_LIKE = {"Q70", "Q72", "Q46"}      # job / organization satisfaction, recommend: close to the outcome itself
NOT_A_SCALE = {"Q91"}                     # telework schedule: categories, not agreement
DEFAULTS = {"source": "demo", "upload_name": None, "upload_bytes": None, "hide_reported": False,
            "min_n": 100, "show_outcome_like": True, "org": None, "unit": None, "rank_by": "any",
            "group_col": "unit", "org_col": "agency"}


# =====================================================================================================
# SESSION STATE
# =====================================================================================================
def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)


# =====================================================================================================
# MODEL AND ANALYSIS OUTPUTS
# =====================================================================================================
@st.cache_resource
def bundle():
    return core.load_bundle(os.path.join(MODELS_DIR, f"fevs_model_{YEAR}.joblib"))


@st.cache_data
def outputs():
    return core.load_outputs(OUT_DIR)


def gov_reported():
    """Government-wide shares from all 2024 respondents, survey-weighted (Reported)."""
    m = bundle()["workforce_actual"]
    return {"any": 100 * (1 - m[0]), "other": 100 * m[1], "fedjob": 100 * m[2], "outside": 100 * m[3]}


def gov_estimated():
    m = bundle()["workforce_pred"]
    return {"any": 100 * (1 - m[0]), "other": 100 * m[1], "fedjob": 100 * m[2], "outside": 100 * m[3]}


# =====================================================================================================
# LOADING AND SCORING A FILE
# =====================================================================================================
@st.cache_data(show_spinner=False)
def _read_demo_bytes():
    with open(DEMO_FILE, "rb") as f:
        return f.read()


@st.cache_data(show_spinner="Scoring respondents with the 2024 model…", max_entries=3)
def score(csv_bytes):
    b = bundle()
    df = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    X, keep, rep = core.prepare_upload(df, b)
    df, X = df[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    P = core.predict(b, X) if len(X) else np.zeros((0, 4))
    w = (pd.to_numeric(df["POSTWT"], errors="coerce").fillna(0).clip(lower=0).to_numpy()
         if "POSTWT" in df.columns else np.ones(len(df)))
    y = None
    if b["target"] in df.columns:
        y = df[b["target"]].astype(str).str.strip().str.upper().map(b["coding"]).fillna(-1).astype(int).to_numpy()
    qcols = set(core.question_columns(b))
    meta = df[[c for c in df.columns if c not in qcols and c != b["target"]]].copy()
    # Per question: share of kept respondents with no answer (for the data check).
    missing = {c: float(X[c].isna().mean()) for c in b["scale_cols"]} if len(X) else {}
    return {"meta": meta, "X": X, "P": P, "w": w, "y": y, "report": rep, "missing": missing,
            "weighted": "POSTWT" in df.columns}


def dataset():
    """The scored dataset for the current session (demo file or the user's upload)."""
    if st.session_state.source == "upload" and st.session_state.upload_bytes:
        d = score(st.session_state.upload_bytes)
        d["name"] = st.session_state.upload_name or "Uploaded file"
    else:
        d = score(_read_demo_bytes())
        d["name"] = DEMO_LABEL
    d = dict(d)
    d["has_reported"] = d["y"] is not None
    if st.session_state.hide_reported:
        d["y"] = None                       # simulate a short survey without the leaving question
    return d


def columns_for(d):
    meta = d["meta"]
    org_col = st.session_state.org_col if st.session_state.org_col in meta.columns else None
    group_col = st.session_state.group_col if st.session_state.group_col in meta.columns else None
    return org_col, group_col


def orgs(d):
    org_col, _ = columns_for(d)
    if org_col is None:
        return ["All respondents"]
    return sorted(d["meta"][org_col].dropna().astype(str).unique())


def org_mask(d, org):
    org_col, _ = columns_for(d)
    if org_col is None or org is None:
        return np.ones(len(d["meta"]), bool)
    return (d["meta"][org_col].astype(str) == org).to_numpy()


def groups_of(d):
    _, group_col = columns_for(d)
    if group_col is None:
        return np.array(["All respondents"] * len(d["meta"]))
    return d["meta"][group_col].fillna("(blank)").astype(str).to_numpy()


# =====================================================================================================
# SHARES
# =====================================================================================================
def est_shares(d, mask):
    return core.shares(d["P"][mask], d["w"][mask]) if mask.any() else None


def rep_shares(d, mask):
    if d["y"] is None:
        return None
    y, w = d["y"][mask], d["w"][mask]
    ok = y >= 0
    if not ok.any():
        return None
    m = np.bincount(y[ok], weights=w[ok], minlength=4) / w[ok].sum()
    return {"any": 100 * (1 - m[0]), "other": 100 * m[1], "fedjob": 100 * m[2], "outside": 100 * m[3]}


def risk_tier(est_any, ref_any):
    """High / Moderate / Low against the government-wide estimate (±2 points). Provisional cut-offs."""
    diff = est_any - ref_any
    return "High" if diff >= 2 else ("Low" if diff <= -2 else "Moderate")


# =====================================================================================================
# WHAT IS DIFFERENT ABOUT A GROUP
# Same arithmetic as hr_core.driver_gaps (odds multiplier = OR per point ** (group avg - workforce avg)), but for
# a chosen kind of leaving, and only for questions whose adjusted link points the same way as the simple link
# (OR < 1: answering higher goes with less leaving). Questions with OR > 1 are positive in the simple data but
# flip once correlated questions are held equal; showing them would read as "worse mission = less risk".
# =====================================================================================================
def driver_items(kind="any", show_outcome_like=True, top_k=15):
    q = bundle()["questions"]
    q = q[(q["type"] == "scale") & ~q["item"].isin(NOT_A_SCALE) & (q[OR_COL[kind]] < 1)]
    if not show_outcome_like:
        q = q[~q["item"].isin(OUTCOME_LIKE)]
    return q.sort_values(IMP_COL[kind], ascending=False).head(top_k)


def driver_gaps(d, mask, kind="any", show_outcome_like=True, top_k=15):
    b = bundle()
    rows = []
    for r in driver_items(kind, show_outcome_like, top_k).itertuples():
        v = d["X"].loc[mask, r.item].to_numpy(dtype=np.float64)
        ww = d["w"][mask]
        ok = ~np.isnan(v)
        if not ok.any():
            continue
        g = float(np.sum(v[ok] * ww[ok]) / np.sum(ww[ok]))
        ref = b["ref_mean"][r.item]
        orr = float(getattr(r, OR_COL[kind]))
        rows.append({"item": r.item, "question": r.text, "importance": 100 * float(getattr(r, IMP_COL[kind])),
                     "group_avg": g, "ref_avg": ref, "difference": g - ref,
                     "odds_effect": float(np.exp((g - ref) * np.log(orr))), "or": orr})
    t = pd.DataFrame(rows)
    return t.sort_values("odds_effect", ascending=False).reset_index(drop=True) if len(t) else t


# =====================================================================================================
# UNIT TABLE FOR ONE ORGANIZATION
# =====================================================================================================
def unit_table(d, org, kind="any"):
    om = org_mask(d, org)
    groups = groups_of(d)
    ref = gov_estimated()
    rows = []
    for g in pd.unique(groups[om]):
        m = om & (groups == g)
        n = int(m.sum())
        r = {"unit": g, "n": n, "hidden": n < st.session_state.min_n}
        if not r["hidden"]:
            e = est_shares(d, m)
            a = rep_shares(d, m)
            r.update({f"est_{k}": e[k] for k in ORDER})
            r.update({f"rep_{k}": (a[k] if a else np.nan) for k in ORDER})
            r["tier"] = risk_tier(e["any"], ref["any"])
            gaps = driver_gaps(d, m, kind, st.session_state.show_outcome_like, top_k=15)
            top = gaps[gaps["odds_effect"] > 1.02].head(1) if len(gaps) else gaps
            if len(top):
                t = top.iloc[0]
                r.update({"main_item": t["item"], "main_question": t["question"], "main_diff": t["difference"],
                          "main_odds": t["odds_effect"]})
        rows.append(r)
    t = pd.DataFrame(rows)
    key = f"est_{kind}"
    if key in t:
        t = t.sort_values(key, ascending=False, na_position="last")
    return t.reset_index(drop=True)


def short_q(text, n=62):
    text = str(text)
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"
