"""Run the full pipeline and regenerate every table and figure.

    python run_pipeline.py
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import config as C
from hea import data, figures, metrics, models


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data
    X, y, class_names, df, info = data.load_dataset()
    base = data.baseline_split(X, y)
    sm = data.smote_before_split(X, y)
    info.update(n_train=len(base["y_train"]), n_test=len(base["y_test"]),
                smote_rows=sm["n_resampled"], smote_synthetic=sm["n_resampled"] - sm["n_original"],
                smote_n_train=len(sm["y_train"]), smote_n_test=len(sm["y_test"]))
    print(json.dumps(info, indent=2))

    # 2. Models
    results, fitted = {}, {}
    for name, (model, feats) in models.baseline_models().items():
        Xtr, Xte = (base["X_train_imp"], base["X_test_imp"]) if feats == "imp" else (base["X_train"], base["X_test"])
        fitted[name], y_pred = models.fit_predict(model, Xtr, base["y_train"], Xte)
        results[name] = (base["y_test"], y_pred)
    for name, model in models.smote_models().items():
        fitted[name], y_pred = models.fit_predict(model, sm["X_train"], sm["y_train"], sm["X_test"])
        results[name] = (sm["y_test"], y_pred)

    # 3. Tables
    table1 = metrics.performance_table(results)
    table1.round(4).to_csv(C.TABLE_DIR / "table1_model_performance.csv", index=False)
    print("\n" + table1.round(4).to_string(index=False))

    best = "RF + SMOTE"
    table2 = metrics.per_class_table(*results[best], class_names)
    table2.round(4).to_csv(C.TABLE_DIR / "table2_per_class_rf_smote.csv", index=False)
    print(f"\n{best} per class:\n" + table2.round(3).to_string(index=False))

    # 4. Figures
    figures.fig1_model_comparison(table1, ["Logistic Regression", "Random Forest", "CatBoost",
                                           "RF + SMOTE", "XGBoost + SMOTE", "MLP + SMOTE"],
                                  C.FIG_DIR / "fig1_model_comparison.png")
    figures.fig2_smote_impact(table1, [("RF", "Random Forest", "RF + SMOTE"),
                                       ("XGBoost", "XGBoost", "XGBoost + SMOTE"),
                                       ("MLP", "MLP", "MLP + SMOTE")],
                              len(base["y_test"]), len(sm["y_test"]), C.FIG_DIR / "fig2_smote_impact.png")
    figures.fig3_confusion_matrices(results, ["RF + SMOTE", "XGBoost + SMOTE", "MLP + SMOTE"], class_names,
                                    C.FIG_DIR / "fig3_confusion_matrices.png")
    figures.fig4_per_class(table2, best, C.FIG_DIR / "fig4_per_class_rf_smote.png")
    imp = figures.fig5_feature_importance(fitted[best], sm["feature_names"], best,
                                          C.FIG_DIR / "fig5_feature_importance_rf_smote.png")
    imp.round(4).to_csv(C.TABLE_DIR / "feature_importance_rf_smote.csv", header=["importance"])
    figures.eda_figures(df, C.CLASS_NAMES, C.FIG_DIR)

    (C.TABLE_DIR / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nFigures -> {C.FIG_DIR}\nTables  -> {C.TABLE_DIR}")


if __name__ == "__main__":
    main()
