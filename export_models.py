"""
Train the FEVS intent-to-leave models and save them for the HR app.

Uses the functions and settings of fevs_logistic_regression.py (same folder), so a saved model is exactly the model
that script reports on: same data cleaning, same train/test split, same choice of C.

For each chosen year it writes to MODELS_DIR:
    fevs_model_<year>.joblib    everything the app needs to score new survey answers (preprocessing, models,
                                question texts, workforce averages, question importance, test metrics)
    demo_survey_<year>.csv      a demo upload: 4,000 real FEVS test-set answers split into 8 made-up units
                                ("Unit A".."Unit H") that differ in risk, plus the true answer for checking

Run:   python export_models.py                 latest year only (enough for the app)
       python export_models.py 2022 2024       chosen years
       python export_models.py all             every year in YEAR_FILES
"""

# =====================================================================================================
# IMPORTS  (the analysis script sets the thread cap before numpy loads, so import it first)
# =====================================================================================================
import os
import sys

import fevs_logistic_regression as fx          # noqa: E402  (your analysis script)

import joblib                                  # noqa: E402
import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402
from sklearn.model_selection import train_test_split   # noqa: E402

# =====================================================================================================
# CONFIGURATION
# =====================================================================================================
MODELS_DIR = "models"
DEMO_ROWS = 4_000                              # respondents in the demo upload file
DEMO_UNITS = 8                                 # made-up units in the demo file


# =====================================================================================================
# HELPERS
# =====================================================================================================
def weighted_item_means(X, w, cols):
    """Survey-weighted average answer per question (respondents who answered)."""
    out = {}
    for c in cols:
        v = X[c].to_numpy(dtype=np.float64)
        ok = ~np.isnan(v)
        out[c] = float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan
    return out


def make_demo(year, data, te, P_te, coding, target, rng):
    """Real test-set answers in made-up units: units are formed from predicted risk plus noise, so they differ."""
    n = min(DEMO_ROWS, len(te))
    pick = rng.choice(len(te), n, replace=False)
    X = data.X.iloc[te].iloc[pick].reset_index(drop=True).copy()
    risk = np.clip(1 - P_te[pick, 0], 1e-6, 1 - 1e-6)
    score = np.log(risk / (1 - risk)) + rng.normal(0, 1.0, n)
    unit_idx = np.minimum((pd.Series(score).rank(pct=True).to_numpy() * DEMO_UNITS).astype(int), DEMO_UNITS - 1)
    X.insert(0, "unit", [f"Unit {chr(ord('A') + i)}" for i in unit_idx])
    for c in data.cat_cols:                                    # back to the file format: blank instead of "NA"
        X[c] = X[c].replace({"NA": np.nan})
    letter_of = {meaning: letter for letter, meaning in coding.items()}
    X[target] = [letter_of[v] for v in data.y.iloc[te].iloc[pick].to_numpy()]
    return X.sample(frac=1, random_state=fx.SEED).reset_index(drop=True)


# =====================================================================================================
# BUILD ONE YEAR'S BUNDLE  (mirrors run_year() in the analysis script)
# =====================================================================================================
def build_bundle(year, path):
    rng = np.random.default_rng(fx.SEED)
    print(f"\n========== {year} ==========", flush=True)

    # --- Codebook and data -------------------------------------------------------------------------------
    cb_path = fx.CODEBOOKS.get(year)
    codebook = fx.read_codebook(cb_path) if cb_path and os.path.exists(cb_path) else {}
    data = fx.load_year(year, path, codebook)
    y_all, w_all = data.y.to_numpy(), data.w.to_numpy()

    # --- Same split, preprocessing and fit as the analysis script ----------------------------------------
    tr, te = train_test_split(np.arange(len(data.X)), test_size=fx.TEST_SIZE, random_state=fx.SEED, stratify=y_all)
    prep = fx.make_prep(data.num_cols, data.cat_cols)
    Xtr = prep.fit_transform(data.X.iloc[tr]).astype(np.float64)
    Xte = prep.transform(data.X.iloc[te]).astype(np.float64)
    fmap = fx.feature_map(prep, data.cat_cols)
    ytr, yte, wtr, wte = y_all[tr], y_all[te], w_all[tr], w_all[te]
    prior = np.bincount(ytr, weights=wtr, minlength=len(fx.CLASSES)) / wtr.sum()
    model, any_model, best_C, _, converged = fx.choose_C_and_fit(Xtr, ytr, wtr)

    # --- Test metrics and question table (identical to the analysis script's) ------------------------------
    P_te = fx.proba4(model, Xte)
    metrics, _, _ = fx.evaluate(P_te, yte, wte, prior, rng)
    questions, _ = fx.question_table(model, any_model, fmap, Xte, data.X.iloc[te].reset_index(drop=True),
                                     yte, wte, data.num_cols, codebook, rng)

    # --- Reference values for scoring new uploads -------------------------------------------------------
    scale_cols = [c for c in data.num_cols if "_" not in c]
    box_cols = [c for c in data.num_cols if "_" in c]
    imputer = prep.named_transformers_["num"].named_steps["imp"]
    medians = dict(zip(data.num_cols, imputer.statistics_))
    ranges = {c: (float(np.nanmin(data.X[c])), float(np.nanmax(data.X[c]))) for c in data.num_cols}
    target = fx.TARGET_COL.get(year, fx.DEFAULT_TARGET)
    coding = fx.ANSWER_CODING.get(year, fx.CODING_FROM_2020)

    bundle = {
        "year": year, "target": target, "coding": coding, "C": best_C, "converged": converged,
        "num_cols": list(data.num_cols), "scale_cols": scale_cols, "box_cols": box_cols,
        "cat_cols": list(data.cat_cols),
        "prep": prep, "model": model, "any_model": any_model,
        "texts": {c: codebook.get(c, {}).get("text", "") for c in data.X.columns},
        "medians": medians, "ranges": ranges,
        "ref_mean": weighted_item_means(data.X, w_all, data.num_cols),
        "workforce_actual": np.bincount(y_all, weights=w_all, minlength=4) / w_all.sum(),
        "workforce_pred": (P_te * wte[:, None]).sum(axis=0) / wte.sum(),
        "questions": questions,
        "metrics": metrics,
        "n_train": len(tr), "n_test": len(te),
    }
    demo = make_demo(year, data, te, P_te, coding, target, rng)
    return bundle, demo


# =====================================================================================================
# MAIN
# =====================================================================================================
def main(args):
    available = {y: p for y, p in fx.YEAR_FILES.items() if os.path.exists(p)}
    if not available:
        print("No data files found. Check YEAR_FILES in fevs_logistic_regression.py.")
        return
    if not args:
        years = [max(available)]
    elif args == ["all"]:
        years = sorted(available)
    else:
        years = [int(a) for a in args]
        missing = [y for y in years if y not in available]
        if missing:
            print(f"No data file for {missing}; available: {sorted(available)}")
            return

    os.makedirs(MODELS_DIR, exist_ok=True)
    for year in years:
        bundle, demo = build_bundle(year, available[year])
        joblib.dump(bundle, os.path.join(MODELS_DIR, f"fevs_model_{year}.joblib"), compress=3)
        demo.to_csv(os.path.join(MODELS_DIR, f"demo_survey_{year}.csv"), index=False)
        m = bundle["metrics"]
        print(f"  saved {MODELS_DIR}/fevs_model_{year}.joblib  (AUC any leaving {m['AUC_any']:.3f}, "
              f"{len(bundle['num_cols']) + len(bundle['cat_cols'])} questions) and demo_survey_{year}.csv", flush=True)
    print("\nDone. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main(sys.argv[1:])
