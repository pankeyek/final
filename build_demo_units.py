"""
Build the demo upload for the Retention Radar app from REAL FEVS units, using only held-out test respondents.

Why: the earlier demo (Unit A..H) grouped people by their predicted risk, so comparing estimated and reported
leaving inside those groups was flattering by construction. This file keeps each respondent's real agency and
sub-agency (LEVEL1), and only the 20% test split the saved model never saw, so unit-level checks are fair.

It reproduces the split of fevs_logistic_regression.py / export_models.py exactly (same cleaning, same
train_test_split, same SEED) and checks that the saved model reproduces the reported test AUC.

Run:  python build_demo_units.py <2024 FEVS csv> <2024 codebook xlsx> [AGENCY codes ...]
      (default agencies: AG HE IN TR)
Writes: models/demo_units_2024.csv
"""
import os
import sys

import fevs_logistic_regression as fx          # sets thread caps before numpy

import joblib                                  # noqa: E402
import numpy as np                             # noqa: E402
import openpyxl                                # noqa: E402
import pandas as pd                            # noqa: E402
from sklearn.model_selection import train_test_split   # noqa: E402

import hr_core as core                         # noqa: E402

YEAR = 2024
OUT = os.path.join("models", f"demo_units_{YEAR}.csv")


def code_names(codebook_path, sheet):
    ws = openpyxl.load_workbook(codebook_path, read_only=True)[sheet]
    out = {}
    for row in ws.iter_rows(values_only=True):
        if row and row[0] and row[1] and str(row[0]).strip().upper() != "CODE":
            out[str(row[0]).strip()] = str(row[1]).strip()
    return out


KEEP_UPPER = {"FPAC": "Farm Production and Conservation", "(NIH)": "(NIH)", "U.S.": "U.S."}
SMALL = {"and", "of", "the", "for", "&"}


def tidy(name):
    """'FOREST SERVICE' -> 'Forest Service'; names already in mixed case are kept."""
    if name != name.upper():
        return name
    words = []
    for i, w in enumerate(name.split()):
        if w in KEEP_UPPER:
            words.append(KEEP_UPPER[w])
        elif i > 0 and w.lower() in SMALL:
            words.append(w.lower())
        else:
            words.append(w.capitalize())
    return " ".join(words)


def main(data_path, cb_path, agencies):
    codebook = fx.read_codebook(cb_path)
    data = fx.load_year(YEAR, data_path, codebook)

    # Same keep rule as load_year, to attach agency / level1 to the kept rows.
    target = fx.TARGET_COL.get(YEAR, fx.DEFAULT_TARGET)
    raw = pd.read_csv(data_path, usecols=["agency", "level1", fx.WEIGHT_COL, target] + data.num_cols,
                      na_values=["X"], low_memory=False)
    coding = fx.answer_coding(YEAR, target, codebook)
    y = raw[target].astype(str).str.strip().str.upper().map(coding)
    w = pd.to_numeric(raw[fx.WEIGHT_COL], errors="coerce").fillna(0)
    scale = [c for c in data.num_cols if "_" not in c]
    answered = raw[scale].apply(pd.to_numeric, errors="coerce").notna().sum(axis=1)
    keep = y.notna() & (w > 0) & (answered >= max(1, len(scale) // 2))
    meta = raw.loc[keep, ["agency", "level1", fx.WEIGHT_COL, target]].reset_index(drop=True)
    assert len(meta) == len(data.X), (len(meta), len(data.X))
    assert np.allclose(meta[fx.WEIGHT_COL].to_numpy(), data.w.to_numpy())

    tr, te = train_test_split(np.arange(len(data.X)), test_size=fx.TEST_SIZE, random_state=fx.SEED,
                              stratify=data.y.to_numpy())

    # Check: the saved model on this test split must give the reported AUC.
    b = joblib.load(os.path.join("models", f"fevs_model_{YEAR}.joblib"))
    P = core.predict(b, data.X.iloc[te])
    m, _, _ = fx.evaluate(P, data.y.iloc[te].to_numpy(), data.w.iloc[te].to_numpy(),
                          b["workforce_actual"], np.random.default_rng(0))
    print(f"test AUC any leaving: {m['AUC_any']:.4f} (bundle says {b['metrics']['AUC_any']:.4f})")

    ag_names = code_names(cb_path, "Agency Variable")
    l1_names = code_names(cb_path, "LEVEL1 Variable")
    X = data.X.iloc[te].reset_index(drop=True)
    M = meta.iloc[te].reset_index(drop=True)
    sel = M["agency"].isin(agencies).to_numpy()
    out = X[sel].copy()
    out.insert(0, "POSTWT", M.loc[sel, fx.WEIGHT_COL].to_numpy())
    unit = M.loc[sel, "level1"].map(l1_names).fillna(M.loc[sel, "level1"]).map(tidy)
    unit = unit.str.replace(r"^All Other (.*)$", r"All other units (\1)", regex=True)
    out.insert(0, "unit", unit.to_numpy())
    out.insert(0, "agency", M.loc[sel, "agency"].map(ag_names).fillna(M.loc[sel, "agency"]).to_numpy())
    out[target] = M.loc[sel, target].to_numpy()
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out):,} held-out respondents")
    print(out.groupby(["agency", "unit"]).size().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["AG", "HE", "IN", "TR"])
