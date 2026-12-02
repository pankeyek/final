import os

N_THREADS = 4
if N_THREADS:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, str(N_THREADS))

#imports
import re
import time
import warnings
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


#the data itself
YEAR_FILES = {                       #responsents' answers to the survey
    2014: "2014_OPM_FEVS_PRDF_revised.csv",
    2015: "2015_OPM_FEVS_PRDF_Redacted.csv",
    2016: "2016_OPM_FEVS_PRDF_Redacted.csv",
    2017: "2017_OPM_FEVS_PRDF_Redacted.csv",
    2018: "2018_OPM_FEVS_PRDF_Redacted.csv",
    2019: "2019_OPM_FEVS_PRDF_Redacted.csv",
    2020: "FEVS_2020_PRDF.csv",
    2021: "2021_OPM_FEVS_PRDF.csv",
    2022: "2022_OPM_FEVS_PRDF_revised.csv",
    2023: "2023_OPM_FEVS_PRDF_Redacted.csv",
    2024: "2024_OPM_FEVS_PRDF_rv20261007 export 2026-10-14 04-13-15.csv",
}
CODEBOOKS = {                        #the questions, the answer measurement, etc.
    2014: "2014 Public Release File Codebook.xlsx",
    2015: "2015_OPM_FEVS_PRDF_Codebook Redacted.xlsx",
    2016: "2016_OPM_FEVS_PRDF_Codebook Redacted.xlsx",
    2017: "2017_OPM_FEVS_PRDF_Codebook Redacted.xlsx",
    2018: "2018_OPM_FEVS_PRDF_Codebook Redacted.xlsx",
    2019: "2019_OPM_FEVS_PRDF_Codebook Redacted.xlsx",
    2020: "2020 PRDF Codebook.xlsx",
    2021: "2021_OPM_FEVS_PRDF_Codebook_r2.xlsx",
    2022: "2022_OPM_FEVS_PRDF_Codebook_r2.xlsx",
    2023: "2023_OPM_FEVS_PRDF_Codebook_Redacted.xlsx",
    2024: "2024_OPM_FEVS_PRDF_Codebook.xlsx",
}
OUT_DIR = "logit_by_year_out"

#columns
WEIGHT_COL = "POSTWT"                #survey weights
DEFAULT_TARGET = "DLEAVING"          #intent to leave
TARGET_COL = {2020: "DLEAVINGB"}     #2020 data is a little weird/special, hence this line

#different years have different letters for "No", "Yes, within the fedgov", "Yes, outside the fedgov", "Yes, other". Sometimes, the order is ABCD; sometimes it's ADCB
CODING_FROM_2020 = {"A": 0, "B": 1, "C": 2, "D": 3}   #post2020 order is ADBC
CODING_2014_2019 = {"A": 0, "B": 2, "C": 3, "D": 1}   #pre2020 order is ABCD
ANSWER_CODING = {year: CODING_2014_2019 for year in range(2014, 2020)}   #if we get hands on new data (2025), it will use post2020 order

#DRETIRE is ignored cause it correlates too much with intent to leave "Yes, other"
EXTRA_FEATURES = []

#lame questions that leak the answer. "Do you intend to leave your work?" predicts intent to leave your work. bad!
LEAK_ITEMS = {
    2019: ["Q76"],                   #"Are you looking for another job because of the partial government shutdown?"
    2022: ["Q93"],
}
CATEGORICAL_FALLBACK = ["Q91"]

#the model
C_GRID = [0.01, 0.1, 1.0]            #smaller - stronger shrinkage
VALID_SHARE = 0.20
MAX_ITER = 1000
TEST_SIZE = 0.20                     #testing split (20% for testing, 80% for training)
SEED = 67                            #six seveeen

#the analysis (not specifically ml)
N_BOOT = 200
IMP_REPEATS = 5
TOP_SHARE = 0.10
N_CAL_BINS = 10
TOP_N = 15                           #questions printed
TREND_MIN_YEARS = 3                  #minimum years for a question to be considered "trendy"
TREND_TOP = 20


#the details
CLASSES = [0, 1, 2, 3]
NAMES = {0: "No", 1: "Other", 2: "Fed job", 3: "Outside"}
LABELS = {0: "No", 1: "Yes, other reason", 2: "Yes, another federal job", 3: "Yes, outside federal govt"}
LEAVE_TYPES = [(1, "other"), (2, "fedjob"), (3, "outside")]
TARGETS = [("any", "any leaving")] + [(key, LABELS[k]) for k, key in LEAVE_TYPES]

#bad questions detector
LEAK_TEXT = re.compile(r"considering leaving|intend to leave|leaving your organization|leave your organization"
                       r"|looking for another job", re.I)
ORDINAL_HINT = re.compile(r"\b(agree|disagree|satisfied|dissatisfied|always|rarely|good|poor|negative)\b", re.I)
ITEM_NAME = re.compile(r"Q\d+(_\d+)?")
REDACTED_TEXT = re.compile(r"has been redacted", re.I)

#colors!
COLORS = {"any": "#3d3d3d", "other": "#257de0", "fedjob": "#f47230", "outside": "#00b894"}
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
EPS = np.finfo(np.float64).eps


#codebook
def var_name(cell):
    """Codebook variable cell -> data column name, or None for an empty cell / header."""
    if cell is None:
        return None
    if isinstance(cell, float) and cell.is_integer():
        cell = int(cell)
    s = str(cell).strip()
    if s == "" or s.upper() == "VARIABLE":
        return None
    return "Q" + s if re.fullmatch(r"\d+(_\d+)?", s) else s


def is_wide_sheet(rows):
    first_cells = [str(r[0]) for r in rows[:3] if r and r[0] is not None]
    return any(c.lower().startswith("item number") for c in first_cells)


def read_wide_sheet(rows, info):
    for row in rows:
        r = tuple(row) + (None,) * 3
        var = var_name(r[0])
        if not var or not ITEM_NAME.fullmatch(var) or var in info or not r[1]:
            continue
        text = re.sub(r"^\d+\.\s*", "", str(r[1]).strip())        #2014 and 2015 data repeat the question number (in the question itself)
        choices = [str(c).strip() for c in r[2:] if c is not None and str(c).strip()]
        info[var] = {"text": text, "choices": choices, "codes": []}


def read_long_sheet(rows, info):
    current, parent_text = None, ""
    for row in rows:
        var, text, code, label = (tuple(row) + (None,) * 4)[:4]
        name = var_name(var)
        if name is not None:
            if name in info:
                current = None
                continue
            current = name
            info[current] = {"text": str(text).strip() if text else "", "choices": [], "codes": []}
            if "_" not in current:
                parent_text = info[current]["text"]
            elif not info[current]["text"] and label is not None:
                info[current]["text"] = f"{str(label).strip()} — {parent_text}"
        if current and code is not None and label is not None:
            info[current]["choices"].append(str(label).strip())
            info[current]["codes"].append(str(code).strip())


def read_codebook(path):
    """Return {variable: {"text": question text, "choices": [answer labels], "codes": [answer codes]}}."""
    info = {}
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = sorted(wb.worksheets, key=lambda ws: "survey item" not in ws.title.lower())
        for ws in sheets:
            rows = list(ws.iter_rows(values_only=True))
            if is_wide_sheet(rows):
                read_wide_sheet(rows, info)
            else:
                read_long_sheet(rows, info)
    finally:
        wb.close()
    return info


def short(text, n=60):
    """Collapse whitespace and cut to n characters (for tables and chart labels)."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def text_key(text):
    """Question wording reduced to lower-case letters and digits, to match the same question across years."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


#making sure DLEAVING categories are not conflated or smth
def meaning_of(label):
    """Answer label text -> meaning index (0 No, 1 Other, 2 Fed job, 3 Outside)."""
    s = label.lower()
    if re.match(r"\s*no\b", s):
        return 0
    if "outside" in s:
        return 3
    if "federal" in s:
        return 2
    return 1


def answer_coding(year, target, codebook):
    coding = ANSWER_CODING.get(year, CODING_FROM_2020)
    entry = codebook.get(target, {})
    found = {c.upper(): lab for c, lab in zip(entry.get("codes", []), entry.get("choices", [])) if c.upper() in coding}
    if len(found) == len(coding):
        from_codebook = {c: meaning_of(lab) for c, lab in found.items()}
        if from_codebook != coding:
            print(f"  WARNING {year}: the codebook's answers for {target} do not match ANSWER_CODING. "
                  f"Codebook: {found}. Check ANSWER_CODING before trusting this year.")
        source = "checked against codebook"
    else:
        source = "codebook does not list the answers; using ANSWER_CODING"
    print(f"  {year}: answers " + ", ".join(f"{c} = {NAMES[k]}" for c, k in sorted(coding.items())) + f" ({source})")
    return coding


#DATA
class YearData(NamedTuple):
    X: pd.DataFrame
    y: pd.Series
    w: pd.Series
    num_cols: list
    cat_cols: list


def find_leak_items(year, codebook):
    """Items listed in LEAK_ITEMS plus any survey item whose codebook text asks about leaving."""
    leak = set(LEAK_ITEMS.get(year, []))
    leak |= {var for var, d in codebook.items() if ITEM_NAME.fullmatch(var) and LEAK_TEXT.search(d["text"])}
    return leak


def split_item_types(items, codebook):
    """Sort survey items into (numeric, boxes, categorical)."""
    boxes = [c for c in items if "_" in c]
    singles = [c for c in items if "_" not in c]

    def is_categorical(c):
        if not codebook:
            return c in CATEGORICAL_FALLBACK
        choices = codebook.get(c, {}).get("choices", [])
        return len(choices) >= 3 and not ORDINAL_HINT.search(" ".join(choices))

    categorical = [c for c in singles if is_categorical(c)]
    numeric = [c for c in singles if c not in categorical]
    return numeric, boxes, categorical


def as_category(s):
    """Answer codes as text ("2.0" -> "2"); blank, missing and "X" all become the category "NA"."""
    s = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    s = s.replace({"nan": "NA", "": "NA", "X": "NA", "<NA>": "NA"})
    return s.fillna("NA").astype(object)


def load_year(year, path, codebook):
    target = TARGET_COL.get(year, DEFAULT_TARGET)
    header = pd.read_csv(path, nrows=0).columns
    if target not in header:
        raise KeyError(f"target column {target!r} not in {path}")
    has_weight = WEIGHT_COL in header
    leak = find_leak_items(year, codebook)
    items = [c for c in header if ITEM_NAME.fullmatch(c) and c not in leak]
    extra = [c for c in EXTRA_FEATURES if c in header and c not in items and c not in (target, WEIGHT_COL)]
    usecols = items + extra + [target] + ([WEIGHT_COL] if has_weight else [])
    #i'm not wasting allat memory on useless 'X's and 'idk's
    raw = pd.read_csv(path, usecols=usecols, na_values=["X"], low_memory=False)

    coding = answer_coding(year, target, codebook)
    y = raw[target].astype(str).str.strip().str.upper().map(coding)
    if has_weight:
        w = pd.to_numeric(raw[WEIGHT_COL], errors="coerce").fillna(0).astype("float64")
    else:
        w = pd.Series(1.0, index=raw.index, dtype="float64")

    num_items, boxes, cat_items = split_item_types(items, codebook)
    cols = {}
    for c in num_items:
        cols[c] = pd.to_numeric(raw[c], errors="coerce").astype("float32")
    for c in boxes:
        cols[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).clip(0, 1).astype("float32")
    for c in cat_items + extra:
        cols[c] = as_category(raw[c])
    X = pd.DataFrame(cols, index=raw.index)
    del raw

    #f a question does not have enough answers, it's useless
    empty = [c for c in num_items if X[c].notna().mean() < 0.01]
    X = X.drop(columns=empty)
    scale_items = [c for c in num_items if c not in empty]
    num_cols = scale_items + boxes
    cat_cols = cat_items + extra

    #if a respondent did not answer enough questions, they're useless
    answered = X[scale_items].notna().sum(axis=1)
    keep = y.notna() & (w > 0) & (answered >= max(1, len(scale_items) // 2))

    print(f"  {year}: {int(keep.sum()):,} of {len(X):,} rows kept | target {target} | {len(num_cols)} numeric + "
          f"{len(cat_cols)} categorical inputs{' ' + str(cat_cols) if cat_cols else ''} | "
          f"excluded as leaking: {sorted(leak & set(header)) or 'none'}"
          f"{' | empty: ' + str(empty) if empty else ''}", flush=True)
    return YearData(X[keep].reset_index(drop=True), y[keep].astype(int).reset_index(drop=True),
                    w[keep].reset_index(drop=True), num_cols, cat_cols)


#preprocessing
#prep for random/new data
def make_prep(num_cols, cat_cols):
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    parts = [("num", num_pipe, num_cols)]
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    return ColumnTransformer(parts)


def feature_map(prep, cat_cols):
    """DataFrame with one row per model input column: source question, kind, scale (SD for numeric inputs)."""
    names = prep.get_feature_names_out()
    scale = prep.named_transformers_["num"].named_steps["sc"].scale_
    rows, i_num = [], 0
    for name in names:
        if name.startswith("num__missingindicator_"):
            src, kind, sd = name[len("num__missingindicator_"):], "no answer (flag)", scale[i_num]
            i_num += 1
        elif name.startswith("num__"):
            src, kind, sd = name[len("num__"):], "answer", scale[i_num]
            i_num += 1
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            src = max((c for c in cat_cols if rest.startswith(c + "_")), key=len)
            kind, sd = f"category = {rest[len(src) + 1:]}", 1.0
        else:
            raise ValueError(f"unexpected model input name {name!r}")
        rows.append({"feature": name, "item": src, "kind": kind, "sd": float(sd)})
    if i_num != len(scale):
        raise ValueError("internal error: feature map does not line up with the scaler")
    return pd.DataFrame(rows)


#MODEL FITTING
def fit_logit(X, y, w, C, label=""):
    t0 = time.time()
    model = LogisticRegression(C=C, max_iter=MAX_ITER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y, sample_weight=w)
    converged = not any(issubclass(c.category, ConvergenceWarning) for c in caught)
    if label:                                                      #i was pissed as fuck at my terminal stopping, hence some text generation while fitting so that the program does not look stuck 
        print(f"      {label}: {time.time() - t0:.0f}s, {int(np.max(model.n_iter_))} optimiser steps", flush=True)
    return model, converged


def proba4(model, X):
    """Class probabilities as an (n, 4) array in class order, even if a class was absent from training."""
    P = np.zeros((X.shape[0], len(CLASSES)), dtype=np.float64)
    P[:, model.classes_] = model.predict_proba(X)
    return P


def choose_C_and_fit(Xtr, ytr, wtr):
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=VALID_SHARE, random_state=SEED, stratify=ytr)
    val_loss = {}
    for i, C in enumerate(C_GRID, 1):
        m, _ = fit_logit(Xtr[fit_idx], ytr[fit_idx], wtr[fit_idx], C,
                         f"fit {i} of {len(C_GRID) + 2} (trying C = {C})")
        P = proba4(m, Xtr[val_idx])
        val_loss[C] = wmean(row_loss(P, ytr[val_idx]), wtr[val_idx])
    best_C = min(val_loss, key=val_loss.get)
    model, converged = fit_logit(Xtr, ytr, wtr, best_C, f"fit {len(C_GRID) + 1} of {len(C_GRID) + 2} (final model)")
    any_model, any_converged = fit_logit(Xtr, (ytr > 0).astype(int), wtr, best_C,
                                         f"fit {len(C_GRID) + 2} of {len(C_GRID) + 2} (any-leaving model)")
    return model, any_model, best_C, val_loss, converged and any_converged


#weighted metrics!
def wmean(v, w):
    return float(np.sum(v * w) / np.sum(w))


def row_loss(P, y):
    """Per-respondent multi-class log-loss."""
    return -np.log(np.clip(P[np.arange(len(y)), y], EPS, 1.0))


def binary_row_loss(p, pos):
    p = np.clip(p, EPS, 1 - EPS)
    return -(pos * np.log(p) + (1 - pos) * np.log(1 - p))


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def auc_prepare(score):
    """Sort order and the start of each group of tied scores."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return order, starts


def weighted_auc(prepared, pos, w):
    """Weighted ROC AUC (ties count half); NaN if one side has no weight."""
    order, starts = prepared
    wp = np.add.reduceat((w * pos)[order], starts)
    wn = np.add.reduceat((w * (1 - pos))[order], starts)
    tot_p, tot_n = wp.sum(), wn.sum()
    if tot_p <= 0 or tot_n <= 0:
        return np.nan
    neg_below = np.cumsum(wn) - wn
    return float(np.sum(wp * (neg_below + 0.5 * wn)) / (tot_p * tot_n))


def balanced_accuracy(y, pred, w):
    """Weighted mean, over the answers present, of the share of each answer predicted correctly."""
    tot = np.bincount(y, weights=w, minlength=len(CLASSES))
    hit = np.bincount(y, weights=w * (pred == y), minlength=len(CLASSES))
    present = tot > 0
    return float(np.mean(hit[present] / tot[present]))


def top_share_stats(score, pos, w, share):
    """Among the `share` highest-scored respondents (by weight): lift = their rate / overall rate,
    capture = the part of all positives that they contain."""
    order = np.argsort(-score, kind="mergesort")
    cw = np.cumsum(w[order])
    top = order[cw <= share * cw[-1]]
    overall = np.sum(w * pos) / np.sum(w)
    in_top = np.sum(w[top] * pos[top])
    if len(top) == 0 or overall == 0:
        return np.nan, np.nan
    return float(in_top / np.sum(w[top]) / overall), float(in_top / np.sum(w * pos))


#MODEL EVALUATION
#confusion matrices
def target_scores(P, y):
    """For each target: (score, positive flag). Any leaving = 1 - P(No)."""
    out = {"any": (1 - P[:, 0], (y > 0).astype(float))}
    for k, key in LEAVE_TYPES:
        out[key] = (P[:, k], (y == k).astype(float))
    return out


def confusion_table(y, pred, w):
    """Survey-weighted confusion matrix, each row (true answer) sums to 1."""
    cm = confusion_matrix(y, pred, labels=CLASSES, sample_weight=w, normalize="true")
    return pd.DataFrame(cm, index=[f"true {NAMES[k]}" for k in CLASSES],
                        columns=[f"pred {NAMES[k]}" for k in CLASSES])


def evaluate(P, y, w, prior, rng):
    """Return (metrics dict, {rule: confusion DataFrame}, calibration DataFrame)."""
    preds = {"argmax": P.argmax(axis=1), "prior_corrected": (P / np.maximum(prior, 1e-12)).argmax(axis=1)}
    loss, loss0 = row_loss(P, y), -np.log(np.clip(prior[y], EPS, 1.0))
    targets = target_scores(P, y)
    prepared = {key: auc_prepare(score) for key, (score, _) in targets.items()}

    def core(wt):
        r = {"pseudo_R2": 1 - np.sum(wt * loss) / np.sum(wt * loss0),
             "bal_acc_prior_corrected": balanced_accuracy(y, preds["prior_corrected"], wt)}
        for key, (_, pos) in targets.items():
            r[f"AUC_{key}"] = weighted_auc(prepared[key], pos, wt)
        return r

    m = core(w)
    m["accuracy"] = wmean(preds["argmax"] == y, w)
    m["acc_baseline"] = wmean(y == prior.argmax(), w)                     #just keep guessing A cause the majority of answers is A ("No, I do not intend to leave")
    m["bal_acc_argmax"] = balanced_accuracy(y, preds["argmax"], w)

    boots = [core(w * rng.poisson(1.0, len(w))) for _ in range(N_BOOT)]
    for name in boots[0]:
        vals = np.array([b[name] for b in boots], dtype=float)
        m[f"{name}_lo"], m[f"{name}_hi"] = np.nanpercentile(vals, [2.5, 97.5])

    for key, (score, pos) in targets.items():
        m[f"lift_top_{key}"], m[f"capture_top_{key}"] = top_share_stats(score, pos, w, TOP_SHARE)

    score, pos = targets["any"]
    edges = np.quantile(score, np.linspace(0, 1, N_CAL_BINS + 1))
    bins = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, N_CAL_BINS - 1)
    cal = pd.DataFrame({"bin": bins, "pred": score * w, "obs": pos * w, "w": w}).groupby("bin").sum()
    cal = pd.DataFrame({"predicted": cal["pred"] / cal["w"], "actual": cal["obs"] / cal["w"], "weight": cal["w"]})
    m["calibration_error_any"] = float(np.sum(np.abs(cal["predicted"] - cal["actual"]) * cal["weight"])
                                       / cal["weight"].sum())

    cms = {rule: confusion_table(y, pred, w) for rule, pred in preds.items()}
    return m, cms, cal


#questions
def full_coefs(model):
    """(4, p) coefficients and (4,) intercepts in class order; NaN rows for classes absent from training."""
    W = np.full((len(CLASSES), model.coef_.shape[1]), np.nan)
    b = np.full(len(CLASSES), np.nan)
    W[model.classes_], b[model.classes_] = model.coef_, model.intercept_
    return W, b


def coefficient_table(model, any_model, fmap, codebook):
    W, _ = full_coefs(model)
    t = fmap.copy()
    t["text"] = [short(codebook.get(i, {}).get("text", ""), 80) for i in t["item"]]
    t["OR_any"] = np.exp(any_model.coef_[0] / t["sd"].to_numpy())
    for k, key in LEAVE_TYPES:
        t[f"OR_{key}"] = np.exp((W[k] - W[0]) / t["sd"].to_numpy())
    return t


def question_importance(model, Xte, y, w, groups, rng):
    W, b = full_coefs(model)
    present = ~np.isnan(b)
    Wp, bp = W[present], b[present]
    Z = Xte @ Wp.T + bp

    def losses(Zp):
        P = np.zeros((len(y), len(CLASSES)))
        P[:, present] = softmax(Zp)
        out = {"overall": wmean(row_loss(P, y), w)}
        for k, key in LEAVE_TYPES:
            out[key] = wmean(binary_row_loss(P[:, k], (y == k).astype(float)), w)
        return out

    base = losses(Z)
    rows = {}
    for item, cols in groups.items():
        contrib = Xte[:, cols] @ Wp[:, cols].T
        inc = {key: [] for key in base}
        for _ in range(IMP_REPEATS):
            perm = rng.permutation(len(y))
            s = losses(Z - contrib + contrib[perm])
            for key in base:
                inc[key].append(s[key] - base[key])
        rows[item] = {f"logloss_increase_{key}": float(np.mean(v)) for key, v in inc.items()}
    return rows


def alone_association(Xraw, y, w, num_cols):
    """2*AUC-1 of each numeric/box question alone: any leaving vs no, and each type vs no."""
    out = {}
    for c in num_cols:
        v = Xraw[c].to_numpy(dtype=np.float64)
        ok = ~np.isnan(v)
        if ok.sum() < 2:
            continue
        prepared = auc_prepare(v[ok])
        yy, ww = y[ok], w[ok]
        r = {"alone_any": 2 * weighted_auc(prepared, (yy > 0).astype(float), ww) - 1}
        for k, key in LEAVE_TYPES:
            keep = ((yy == 0) | (yy == k)).astype(float)                  # compare this type with "No" only
            r[f"alone_{key}"] = 2 * weighted_auc(prepared, (yy == k).astype(float), ww * keep) - 1
        r["answered_share"] = float(ok.mean())
        out[c] = r
    return out


def question_table(model, any_model, fmap, Xte, Xraw_te, y, w, num_cols, codebook, rng):
    groups = {item: idx.to_numpy() for item, idx in fmap.groupby("item", sort=False).groups.items()}
    imp = question_importance(model, Xte, y, w, groups, rng)
    alone = alone_association(Xraw_te, y, w, num_cols)
    coefs = coefficient_table(model, any_model, fmap, codebook)
    answer_rows = coefs[coefs["kind"] == "answer"].set_index("item")

    rows = []
    for item in groups:
        r = {"item": item, "text": codebook.get(item, {}).get("text", ""),
             "type": "category" if item not in num_cols else ("tick box" if "_" in item else "scale")}
        r.update(imp[item])
        for col in ["OR_any"] + [f"OR_{key}" for _, key in LEAVE_TYPES]:
            r[col] = answer_rows.at[item, col] if item in answer_rows.index else np.nan
        r.update(alone.get(item, {}))
        rows.append(r)
    t = pd.DataFrame(rows)
    for key in ["overall"] + [key for _, key in LEAVE_TYPES]:
        raw = t[f"logloss_increase_{key}"].clip(lower=0)
        t.insert(t.columns.get_loc(f"logloss_increase_{key}"), f"importance_{key}",
                 raw / raw.sum() if raw.sum() > 0 else np.nan)
    t = t.sort_values("importance_overall", ascending=False).reset_index(drop=True)
    t.insert(1, "rank", np.arange(1, len(t) + 1))
    return t, coefs


#each year graphs
RULE_TITLES = {"argmax": "Most likely answer (argmax)", "prior_corrected": "Prior-corrected"}


def draw_confusion(ax, cm, title, full_row_labels=True, row_counts=None):
    """Draw one row-normalised confusion matrix as an annotated heatmap; returns the image for a colour bar."""
    values = cm.to_numpy()
    im = ax.imshow(values, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = values[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 else "#1a1a1a", fontweight="bold" if i == j else "normal")
    if full_row_labels:
        ylabels = [LABELS[k] if row_counts is None else f"{LABELS[k]}  (n={row_counts[k]:,})" for k in CLASSES]
        ax.set_ylabel("True answer")
    else:
        ylabels = [NAMES[k] for k in CLASSES]
    ax.set_xticks(range(len(CLASSES)), [NAMES[k] for k in CLASSES], fontsize=8)
    ax.set_yticks(range(len(CLASSES)), ylabels, fontsize=8)
    ax.set_xlabel("Predicted answer")
    ax.set_title(title, fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def plot_confusion_year(year, cms, y_test, path):
    counts = np.bincount(np.asarray(y_test), minlength=len(CLASSES))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for col, (ax, rule) in enumerate(zip(axes, RULE_TITLES)):
        im = draw_confusion(ax, cms[rule], RULE_TITLES[rule], full_row_labels=(col == 0), row_counts=counts)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Share of true answer (weighted)")
    fig.suptitle(f"{year}: logistic-regression confusion matrices, test set (rows sum to 100%)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_questions_year(year, q, path):
    """Top 10 questions: overall and for each type of leaving."""
    panels = [("overall", "Overall (all four answers)", "#3d3d3d")] + \
             [(key, f"Spotting: {LABELS[k]}", COLORS[key]) for k, key in LEAVE_TYPES]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    for ax, (key, title, color) in zip(axes.ravel(), panels):
        top = q.sort_values(f"importance_{key}", ascending=False).head(10)[::-1]
        labels = [f"{i}  {short(t, 55)}" if t else i for i, t in zip(top["item"], top["text"])]
        ax.barh(labels, 100 * top[f"importance_{key}"], color=color, height=0.6)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("% of total importance")
        ax.tick_params(axis="y", labelsize=7, length=0)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(f"{year}: which questions the model relies on")
    fig.savefig(path, dpi=130)
    plt.close(fig)


#one year's cycle
#preprocess, fit, evaluate, save, and allat stuff
def fmt3(v):
    return f"{v:.3f}"


def run_year(year, path):
    #the wait is so fucking annoying that i need a constant time clarification
    timings, t_step = {}, time.time()

    def announce(step):
        print(f"  {year}: {step} ...", flush=True)

    def lap(step, next_step=None):
        nonlocal t_step
        timings[step] = time.time() - t_step
        t_step = time.time()
        if next_step:
            announce(next_step)

    rng = np.random.default_rng(SEED)

    announce("loading data")
    cb_path = CODEBOOKS.get(year)
    codebook = read_codebook(cb_path) if cb_path and os.path.exists(cb_path) else {}
    if not codebook:
        print(f"  {year}: no codebook found, question text will be missing")
    data = load_year(year, path, codebook)
    y_all, w_all = data.y.to_numpy(), data.w.to_numpy()
    shares = np.bincount(y_all, weights=w_all, minlength=len(CLASSES)) / w_all.sum()
    lap("load data", "preparing inputs")

    #train-test split and preprocessing
    tr, te = train_test_split(np.arange(len(data.X)), test_size=TEST_SIZE, random_state=SEED, stratify=y_all)
    prep = make_prep(data.num_cols, data.cat_cols)
    Xtr = prep.fit_transform(data.X.iloc[tr]).astype(np.float64)
    Xte = prep.transform(data.X.iloc[te]).astype(np.float64)
    fmap = feature_map(prep, data.cat_cols)
    ytr, yte, wtr, wte = y_all[tr], y_all[te], w_all[tr], w_all[te]
    prior = np.bincount(ytr, weights=wtr, minlength=len(CLASSES)) / wtr.sum()     # weighted training shares
    lap("preprocess", f"fitting logistic regression on {len(tr):,} rows (trying C = {C_GRID})")

    #fitting
    model, any_model, best_C, val_loss, converged = choose_C_and_fit(Xtr, ytr, wtr)
    print(f"  {year}: chose C = {best_C} (validation log-loss: "
          + ", ".join(f"C={c}: {v:.4f}" for c, v in val_loss.items()) + ")"
          + ("" if converged else " | WARNING: optimiser did not fully converge; raise MAX_ITER"), flush=True)
    lap("fit", "evaluating on the test set")

    #evaluation
    P = proba4(model, Xte)
    metrics, cms, cal = evaluate(P, yte, wte, prior, rng)
    lap("evaluate", f"analysing {data.X.shape[1]} questions")

    #questions
    questions, coefs = question_table(model, any_model, fmap, Xte, data.X.iloc[te].reset_index(drop=True),
                                      yte, wte, data.num_cols, codebook, rng)
    lap("questions", "saving tables and figures")

    #save
    questions.to_csv(os.path.join(OUT_DIR, f"questions_{year}.csv"), index=False)
    coefs.to_csv(os.path.join(OUT_DIR, f"coefficients_{year}.csv"), index=False)
    cms["prior_corrected"].to_csv(os.path.join(OUT_DIR, f"confusion_{year}.csv"))
    cms["argmax"].to_csv(os.path.join(OUT_DIR, f"confusion_argmax_{year}.csv"))
    plot_confusion_year(year, cms, yte, os.path.join(OUT_DIR, f"confusion_{year}.png"))
    plot_questions_year(year, questions, os.path.join(OUT_DIR, f"questions_{year}.png"))
    lap("save")

    #print
    print(f"  {year}: time per step: " + ", ".join(f"{k} {v:.0f}s" for k, v in timings.items())
          + f" | total {sum(timings.values()):.0f}s")
    print(f"\n  {year} test results (95% interval in brackets):")
    for name in ["pseudo_R2", "AUC_any", "AUC_other", "AUC_fedjob", "AUC_outside", "bal_acc_prior_corrected"]:
        print(f"    {name:<26}{metrics[name]:.3f}  [{metrics[name + '_lo']:.3f}, {metrics[name + '_hi']:.3f}]")
    print(f"    {'accuracy':<26}{metrics['accuracy']:.3f}  (always guessing 'No': {metrics['acc_baseline']:.3f})")
    for key, label in TARGETS:
        print(f"    top {TOP_SHARE:.0%} highest risk for {label}: {metrics[f'lift_top_{key}']:.1f}x the average rate, "
              f"contains {metrics[f'capture_top_{key}']:.0%} of them")
    for rule in RULE_TITLES:
        print(f"\n  {year} confusion matrix, {RULE_TITLES[rule].lower()} (rows = truth, row-normalised, weighted):")
        print(cms[rule].to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\n  {year} top {TOP_N} questions (importance = % of the model's total importance; "
          f"OR = odds ratio per answer point):")
    show = questions.head(TOP_N)[["item", "text", "importance_overall", "importance_other", "importance_fedjob",
                                  "importance_outside", "OR_any", "alone_any"]].copy()
    show["text"] = show["text"].map(lambda s: short(s, 50))
    for c in [c for c in show if c.startswith("importance_")]:
        show[c] = (100 * show[c]).map(lambda v: f"{v:.1f}%")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    info = {"year": year, "n_train": len(tr), "n_test": len(te), "C": best_C, "converged": converged}
    info.update({f"share_{NAMES[k].lower().replace(' ', '')}": shares[k] for k in CLASSES})
    info["share_any_leaving"] = 1 - shares[0]
    return {**info, **metrics}, questions, cms, cal


#cross year stuff
def style_axes(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_auc_by_year(s, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label in TARGETS:
        col = f"AUC_{key}"
        err = [s[col] - s[col + "_lo"], s[col + "_hi"] - s[col]]
        ax.errorbar(s.index, s[col], yerr=err, marker="o", markersize=5, linewidth=2, capsize=3,
                    color=COLORS[key], label=label)
    ax.set(title="How well each answer can be predicted (test AUC, 95% intervals; 0.5 = chance)",
           xlabel="Survey year", ylabel="AUC")
    ax.set_xticks(list(s.index))
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_outcome_shares(s, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    series = [("share_any_leaving", "any leaving", COLORS["any"])] + \
             [(f"share_{NAMES[k].lower().replace(' ', '')}", LABELS[k], COLORS[key]) for k, key in LEAVE_TYPES]
    for col, label, color in series:
        ax.plot(s.index, 100 * s[col], marker="o", markersize=5, linewidth=2, color=color, label=label)
    ax.set(title="Share of employees considering leaving, by reason (survey-weighted)",
           xlabel="Survey year", ylabel="% of employees")
    ax.set_xticks(list(s.index))
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fit_by_year(s, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (col, title) in zip(axes, [("pseudo_R2", "Pseudo-R² (share of uncertainty explained)"),
                                        ("bal_acc_prior_corrected", "Balanced accuracy, prior-corrected (chance = 0.25)")]):
        err = [s[col] - s[col + "_lo"], s[col + "_hi"] - s[col]]
        ax.errorbar(s.index, s[col], yerr=err, marker="o", markersize=5, linewidth=2, capsize=3, color=COLORS["other"])
        ax.set(title=title, xlabel="Survey year")
        ax.set_xticks(list(s.index))
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_grid(cms_by_year, path):
    years = list(cms_by_year)
    fig, axes = plt.subplots(len(years), 2, figsize=(9.5, 3.9 * len(years)), squeeze=False, layout="constrained")
    for row, yr in zip(axes, years):
        for col, (ax, rule) in enumerate(zip(row, RULE_TITLES)):
            im = draw_confusion(ax, cms_by_year[yr][rule], f"{yr}: {RULE_TITLES[rule]}", full_row_labels=(col == 0))
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="Share of true answer (weighted)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_grid(cal_by_year, path):
    years = list(cal_by_year)
    ncol = min(4, len(years))
    nrow = int(np.ceil(len(years) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow), squeeze=False, layout="constrained")
    for ax in axes.ravel()[len(years):]:
        ax.axis("off")
    for ax, yr in zip(axes.ravel(), years):
        cal = cal_by_year[yr]
        ax.plot([0, 1], [0, 1], color="#bdbdbd", linewidth=1)
        ax.plot(cal["predicted"], cal["actual"], marker="o", markersize=4, linewidth=2, color=COLORS["any"])
        ax.set(title=str(yr), xlim=(0, 1), ylim=(0, 1))
        ax.tick_params(labelsize=7)
    fig.supxlabel("Predicted share considering leaving (risk decile)")
    fig.supylabel("Actual share")
    fig.suptitle("Calibration: points on the grey line = predictions match reality")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_question_trends(questions_by_year):
    """Long table: one row per question per year, matched across years by exact wording."""
    rows = []
    for yr, q in questions_by_year.items():
        seen = set()
        for r in q.itertuples():
            if not r.text or REDACTED_TEXT.search(r.text):
                continue
            key = text_key(r.text)
            if key in seen:
                key = f"{key} [{r.item}]"
            seen.add(key)
            rows.append({"key": key, "text": r.text, "year": yr, "item": r.item, "rank": r.rank,
                         "importance_overall": r.importance_overall, "importance_other": r.importance_other,
                         "importance_fedjob": r.importance_fedjob, "importance_outside": r.importance_outside,
                         "OR_any": r.OR_any, "alone_any": getattr(r, "alone_any", np.nan)})
    return pd.DataFrame(rows)


def top_trend_questions(trends, col, n):
    """Questions with the highest average `col` among those asked in at least TREND_MIN_YEARS years."""
    if trends.empty:
        return pd.DataFrame()
    g = trends.groupby("key").agg(text=("text", "last"), years=("year", "nunique"), mean=(col, "mean"))
    min_years = min(TREND_MIN_YEARS, trends["year"].nunique())
    return g[g["years"] >= min_years].sort_values("mean", ascending=False).head(n)


def plot_question_trends(trends, path):
    top = top_trend_questions(trends, "importance_overall", TREND_TOP)
    if top.empty:
        return
    years = sorted(trends["year"].unique())
    grid = (trends[trends["key"].isin(top.index)]
            .pivot_table(index="key", columns="year", values="importance_overall")
            .reindex(index=top.index, columns=years))
    values = 100 * grid.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.0 * len(years) + 6, 0.42 * len(top) + 1.8))
    ax.set_facecolor("#f2f2f2")
    im = ax.imshow(np.ma.masked_invalid(values), cmap=SEQ_CMAP, vmin=0, vmax=np.nanmax(values), aspect="auto")
    vmax = np.nanmax(values)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if values[i, j] > 0.55 * vmax else "#1a1a1a")
    ax.set_xticks(range(len(years)), years)
    ax.set_yticks(range(len(top)), [short(t, 70) for t in top["text"]], fontsize=7)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="% of total importance that year")
    ax.set_title("Most important questions across years (matched by exact wording; grey = not asked)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def findings_text(s, trends):
    """Key results as plain sentences."""
    lines = []
    yrs = list(s.index)

    #answer easiest to predict (probably "Yes, outside the federal government" cause these poor people are not paid anything
    keys = [key for _, key in LEAVE_TYPES]
    mean_auc = {key: s[f"AUC_{key}"].mean() for key in keys}
    order = sorted(keys, key=mean_auc.get, reverse=True)
    names = dict((key, label) for key, label in TARGETS)
    lines.append("EASIEST TO HARDEST TO PREDICT (average test AUC over the years; 0.5 = chance, 1 = perfect):")
    for key in order:
        best_years = int((s[[f"AUC_{k}" for k in keys]].idxmax(axis=1) == f"AUC_{key}").sum())
        lines.append(f"  {names[key]:<28} {mean_auc[key]:.3f}  (range {s[f'AUC_{key}'].min():.3f}-"
                     f"{s[f'AUC_{key}'].max():.3f}; easiest type in {best_years} of {len(yrs)} years)")
    lines.append(f"  {'any leaving':<28} {s['AUC_any'].mean():.3f}  (range {s['AUC_any'].min():.3f}-"
                 f"{s['AUC_any'].max():.3f})")

    #best and worst years
    if len(yrs) > 1:
        hi, lo = s["AUC_any"].idxmax(), s["AUC_any"].idxmin()
        overlap = s.at[lo, "AUC_any_hi"] >= s.at[hi, "AUC_any_lo"]
        lines.append(f"\nBEST / WORST YEAR for spotting any leaving: {hi} (AUC {s.at[hi, 'AUC_any']:.3f}) / "
                     f"{lo} ({s.at[lo, 'AUC_any']:.3f}); their 95% intervals "
                     f"{'overlap, so the difference may be noise' if overlap else 'do not overlap, so the difference is real'}.")
    lines.append(f"Pseudo-R² ranges {s['pseudo_R2'].min():.3f}-{s['pseudo_R2'].max():.3f}: the survey explains "
                 f"roughly {100 * s['pseudo_R2'].mean():.0f}% of the uncertainty about who is considering leaving.")

    #the trends
    first, last = yrs[0], yrs[-1]
    peak = s["share_any_leaving"].idxmax()
    lines.append(f"\nSHARE CONSIDERING LEAVING: {100 * s.at[first, 'share_any_leaving']:.1f}% in {first}, "
                 f"{100 * s.at[last, 'share_any_leaving']:.1f}% in {last}, highest {100 * s.at[peak, 'share_any_leaving']:.1f}% "
                 f"in {peak}.")
    for k, key in LEAVE_TYPES:
        col = f"share_{NAMES[k].lower().replace(' ', '')}"
        lines.append(f"  {LABELS[k]:<28} {100 * s.at[first, col]:.1f}% -> {100 * s.at[last, col]:.1f}%")

    #which questions to target
    lines.append(f"\nTARGETING: the {TOP_SHARE:.0%} of employees the model rates most at risk contain, on average,")
    for key, label in TARGETS:
        lines.append(f"  {100 * s[f'capture_top_{key}'].mean():.0f}% of those answering '{label}' "
                     f"({s[f'lift_top_{key}'].mean():.1f}x their average rate)")

    #questions
    if not trends.empty:
        min_years = min(TREND_MIN_YEARS, trends["year"].nunique())
        lines.append(f"\nMOST IMPORTANT QUESTIONS across years (asked in at least {min_years} "
                     f"year{'s' if min_years > 1 else ''}; average % of total importance):")
        for col, label in [("importance_overall", "overall")] + [(f"importance_{key}", f"for '{LABELS[k]}'")
                                                                  for k, key in LEAVE_TYPES]:
            top = top_trend_questions(trends, col, 5 if col == "importance_overall" else 3)
            lines.append(f"  {label}:")
            for r in top.itertuples():
                lines.append(f"    {100 * r.mean:4.1f}%  {short(r.text, 90)}  ({r.years} years)")

        #questions that moved in importance the most
        both = trends[trends["year"].isin([first, last])].pivot_table(index="key", columns="year",
                                                                      values="importance_overall")
        if first != last and {first, last} <= set(both.columns):
            both = both.dropna()
            if len(both):
                both["change"] = both[last] - both[first]
                text = trends.groupby("key")["text"].last()
                lines.append(f"\nBIGGEST CHANGES in importance, {first} -> {last} (questions asked in both years; "
                             "changes of at least 0.5 points):")
                big = both[both["change"].abs() >= 0.005]                   # ignore changes under 0.5 points
                for label, part in [("up", big[big["change"] > 0].sort_values("change", ascending=False).head(3)),
                                    ("down", big[big["change"] < 0].sort_values("change").head(3))]:
                    for key, r in part.iterrows():
                        lines.append(f"  {label:>4}: {100 * r[first]:4.1f}% -> {100 * r[last]:4.1f}%  "
                                     f"{short(text[key], 80)}")
    return "\n".join(lines)


def summarize(results, questions_by_year, cms_by_year, cal_by_year):
    s = pd.DataFrame(results).set_index("year").sort_index()
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print("\n" + "=" * 18 + " SUMMARY (test set) " + "=" * 18)
    cols = ["n_test", "C", "pseudo_R2", "accuracy", "acc_baseline", "bal_acc_prior_corrected", "AUC_any",
            "AUC_other", "AUC_fedjob", "AUC_outside", "share_any_leaving"]
    print(s[cols].to_string(float_format=fmt3))

    trends = build_question_trends(questions_by_year)
    trends.to_csv(os.path.join(OUT_DIR, "question_trends.csv"), index=False)

    plot_auc_by_year(s, os.path.join(OUT_DIR, "auc_by_year.png"))
    plot_outcome_shares(s, os.path.join(OUT_DIR, "outcome_shares_by_year.png"))
    plot_fit_by_year(s, os.path.join(OUT_DIR, "fit_by_year.png"))
    plot_confusion_grid(cms_by_year, os.path.join(OUT_DIR, "confusion_by_year.png"))
    plot_calibration_grid(cal_by_year, os.path.join(OUT_DIR, "calibration_by_year.png"))
    plot_question_trends(trends, os.path.join(OUT_DIR, "question_trends.png"))

    text = findings_text(s, trends)
    with open(os.path.join(OUT_DIR, "findings.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + "=" * 18 + " FINDINGS " + "=" * 18 + "\n" + text)


#скука смертная
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results, questions_by_year, cms_by_year, cal_by_year = [], {}, {}, {}
    for year, path in sorted(YEAR_FILES.items()):
        if not os.path.exists(path):
            print(f"[skip] {year}: {path} not found")
            continue
        print(f"\n{'=' * 18} {year} {'=' * 18}")
        r, questions_by_year[year], cms_by_year[year], cal_by_year[year] = run_year(year, path)
        results.append(r)

    if not results:
        print("No data files found. Edit YEAR_FILES.")
        return
    summarize(results, questions_by_year, cms_by_year, cal_by_year)
    print(f"\nDone. Everything is in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
