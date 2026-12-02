"""
Core logic of the FEVS HR prototype. No Streamlit in here, so every calculation can be tested on its own.

    find_bundles / load_bundle    the saved models written by export_models.py
    load_outputs                  the tables and charts written by fevs_logistic_regression.py
    prepare_upload                turn an uploaded survey file into model inputs (same rules as the analysis script)
    predict                       probability of each answer (No / Other / Fed job / Outside) per respondent
    group_table                   expected shares per group, with small groups hidden
    driver_gaps                   where a group's answers differ from the workforce, and how much that moves the odds
    what_if                       predicted shares after shifting answers on chosen questions
"""

# =====================================================================================================
# IMPORTS AND CONSTANTS
# =====================================================================================================
import glob
import os
import re

import joblib
import numpy as np
import pandas as pd

CLASSES = [0, 1, 2, 3]
KEYS = ["no", "other", "fedjob", "outside"]                         # column suffixes, in class order
LABELS = {"any": "Considering leaving (any reason)", "other": "Other reason (retirement, personal, ...)",
          "fedjob": "To another federal job", "outside": "To a job outside federal government"}
SHORT = {"any": "Any leaving", "other": "Other reason", "fedjob": "Fed job", "outside": "Outside govt"}


# =====================================================================================================
# LOADING: saved models and the analysis script's outputs
# =====================================================================================================
def find_bundles(models_dir):
    """{year: path} for every fevs_model_<year>.joblib in models_dir."""
    out = {}
    for path in glob.glob(os.path.join(models_dir, "fevs_model_*.joblib")):
        m = re.search(r"fevs_model_(\d{4})\.joblib$", path)
        if m:
            out[int(m.group(1))] = path
    return dict(sorted(out.items()))


def load_bundle(path):
    return joblib.load(path)


def load_outputs(out_dir):
    """Everything fevs_logistic_regression.py wrote; missing pieces are None / empty."""
    def read(name, **kw):
        p = os.path.join(out_dir, name)
        return pd.read_csv(p, **kw) if os.path.exists(p) else None

    summary = read("summary.csv", index_col="year")
    questions, confusion = {}, {}
    for p in glob.glob(os.path.join(out_dir, "questions_*.csv")):
        m = re.search(r"questions_(\d{4})\.csv$", p)
        if m:
            questions[int(m.group(1))] = pd.read_csv(p)
    for p in glob.glob(os.path.join(out_dir, "confusion_*.csv")):
        m = re.search(r"confusion_(argmax_)?(\d{4})\.csv$", p)
        if m:
            rule = "argmax" if m.group(1) else "prior_corrected"
            confusion.setdefault(int(m.group(2)), {})[rule] = pd.read_csv(p, index_col=0)
    findings_path = os.path.join(out_dir, "findings.txt")
    findings = open(findings_path, encoding="utf-8").read() if os.path.exists(findings_path) else None
    images = {name: os.path.join(out_dir, f"{name}.png")
              for name in ["auc_by_year", "outcome_shares_by_year", "fit_by_year", "question_trends",
                           "calibration_by_year"]
              if os.path.exists(os.path.join(out_dir, f"{name}.png"))}
    return {"summary": summary, "trends": read("question_trends.csv"), "questions": dict(sorted(questions.items())),
            "confusion": dict(sorted(confusion.items())), "findings": findings, "images": images}


# =====================================================================================================
# PREPARING AN UPLOADED SURVEY FILE
# Same rules as the analysis script: "X" and blanks are missing; tick boxes blank = 0; categories as text.
# A question missing from the file entirely is filled with the workforce median (counted as answered), so it
# does not push predictions either way; the report lists these questions.
# =====================================================================================================
def as_category(s):
    s = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    s = s.replace({"nan": "NA", "": "NA", "X": "NA", "<NA>": "NA", "None": "NA"})
    return s.fillna("NA").astype(object)


def question_columns(bundle):
    return bundle["num_cols"] + bundle["cat_cols"]


def prepare_upload(df, bundle):
    """-> (model-input DataFrame, kept-row mask, report dict)."""
    n = len(df)
    missing = [c for c in question_columns(bundle) if c not in df.columns]
    cols = {}
    for c in bundle["scale_cols"]:
        if c in df.columns:
            cols[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")   # float32 as in training
        else:
            cols[c] = pd.Series(bundle["medians"][c], index=df.index, dtype="float32")
    for c in bundle["box_cols"]:
        if c in df.columns:
            cols[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0, 1).astype("float32")
        else:
            cols[c] = pd.Series(0.0, index=df.index, dtype="float32")
    for c in bundle["cat_cols"]:
        cols[c] = as_category(df[c]) if c in df.columns else pd.Series("NA", index=df.index, dtype=object)
    X = pd.DataFrame(cols, index=df.index)

    # Same rule as in training: keep respondents who answered at least half of the scale questions in the file.
    present_scales = [c for c in bundle["scale_cols"] if c in df.columns]
    answered = X[present_scales].notna().sum(axis=1) if present_scales else pd.Series(0, index=df.index)
    keep = (answered >= max(1, len(present_scales) // 2)).to_numpy() if present_scales else np.zeros(n, bool)

    report = {"rows": n, "rows_used": int(keep.sum()), "missing": missing,
              "n_questions": len(question_columns(bundle)),
              "important_missing": [c for c in bundle["questions"].head(10)["item"] if c in missing]}
    return X, keep, report


def predict(bundle, X):
    """(n, 4) probabilities in class order No, Other, Fed job, Outside."""
    T = bundle["prep"].transform(X).astype(np.float64)
    model = bundle["model"]
    P = np.zeros((len(X), len(CLASSES)))
    P[:, model.classes_] = model.predict_proba(T)
    return P


# =====================================================================================================
# GROUP RESULTS
# =====================================================================================================
def shares(P, w):
    """Weighted average probabilities -> {"any", "other", "fedjob", "outside"} in %."""
    m = (P * w[:, None]).sum(axis=0) / w.sum()
    return {"any": 100 * (1 - m[0]), "other": 100 * m[1], "fedjob": 100 * m[2], "outside": 100 * m[3]}


def actual_shares(answers, w, coding):
    """Same as shares() but from true answers (letters), when the upload contains them."""
    y = pd.Series(answers).astype(str).str.strip().str.upper().map(coding).to_numpy()
    ok = ~pd.isna(y)
    if not ok.any():
        return None
    y, w = y[ok].astype(int), w[ok]
    m = np.bincount(y, weights=w, minlength=4) / w.sum()
    return {"any": 100 * (1 - m[0]), "other": 100 * m[1], "fedjob": 100 * m[2], "outside": 100 * m[3]}


def group_table(P, groups, w, min_n, workforce, actual=None, coding=None):
    """One row per group: respondents, expected % per answer, ratio to the workforce. Groups below min_n are
    hidden (values blank) to protect anonymity."""
    groups = pd.Series(groups).fillna("(blank)").astype(str).to_numpy()
    wf_any = 100 * (1 - workforce[0])
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        r = {"group": g, "respondents": int(m.sum()), "hidden": bool(m.sum() < min_n)}
        if not r["hidden"]:
            r.update({f"pred_{k}": v for k, v in shares(P[m], w[m]).items()})
            r["vs_workforce"] = r["pred_any"] / wf_any
            if actual is not None and coding is not None:
                a = actual_shares(actual[m], w[m], coding)
                if a:
                    r["actual_any"] = a["any"]
        rows.append(r)
    t = pd.DataFrame(rows)
    order = t["pred_any"] if "pred_any" in t else pd.Series(0, index=t.index)
    return t.assign(_o=order.fillna(-1)).sort_values("_o", ascending=False).drop(columns="_o").reset_index(drop=True)


# =====================================================================================================
# WHAT IS DIFFERENT ABOUT A GROUP
# For the most important scale questions: the group's average answer vs the workforce average, and the effect of
# that difference on the odds of considering leaving, from the any-leaving model (holding other questions fixed):
#     odds multiplier = OR_per_point ** (group average - workforce average)
# Above 1 = this difference raises the group's odds of considering leaving.
# =====================================================================================================
def driver_gaps(bundle, X, mask, w, top_k=15):
    q = bundle["questions"]
    q = q[(q["type"] == "scale") & q["OR_any"].notna()].head(top_k)
    rows = []
    for r in q.itertuples():
        v = X.loc[mask, r.item].to_numpy(dtype=np.float64)
        ww = w[mask]
        ok = ~np.isnan(v)
        if not ok.any():
            continue
        g_mean = float(np.sum(v[ok] * ww[ok]) / np.sum(ww[ok]))
        ref = bundle["ref_mean"][r.item]
        gap = g_mean - ref
        rows.append({"item": r.item, "question": r.text, "importance": 100 * r.importance_overall,
                     "group_avg": g_mean, "workforce_avg": ref, "difference": gap,
                     "odds_effect": float(np.exp(gap * np.log(r.OR_any)))})
    t = pd.DataFrame(rows)
    return t.sort_values("odds_effect", ascending=False).reset_index(drop=True) if len(t) else t


# =====================================================================================================
# WHAT-IF: shift the answers on chosen questions and predict again
# Answers move by `delta` points for respondents who answered, kept within the range seen in the FEVS data.
# =====================================================================================================
def what_if(bundle, X, mask, w, shifts):
    """-> (baseline shares, scenario shares) for the rows in mask; shifts = {item: delta in answer points}."""
    Xg = X.loc[mask]
    Xs = Xg.copy()
    for item, delta in shifts.items():
        lo, hi = bundle["ranges"][item]
        Xs[item] = (Xs[item] + delta).clip(lo, hi)                # NaN (no answer) stays NaN
    wg = w[mask]
    return shares(predict(bundle, Xg), wg), shares(predict(bundle, Xs), wg)


# =====================================================================================================
# TEMPLATES FOR HR
# =====================================================================================================
def template_csv(bundle):
    """Empty upload file with the right column names (a unit column first)."""
    return pd.DataFrame(columns=["unit"] + question_columns(bundle)).to_csv(index=False)


def dictionary_csv(bundle):
    """Question dictionary: code, wording, type, answer range."""
    rows = []
    for c in question_columns(bundle):
        typ = "category" if c in bundle["cat_cols"] else ("tick box (1 = ticked)" if c in bundle["box_cols"] else "scale")
        lo, hi = bundle["ranges"].get(c, (np.nan, np.nan))
        rows.append({"column": c, "question": bundle["texts"].get(c, ""), "type": typ,
                     "answer range": "" if typ != "scale" else f"{lo:g}-{hi:g} (X or blank = no answer)"})
    return pd.DataFrame(rows).to_csv(index=False)
