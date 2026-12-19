"""Manuscript figures. Every plotted number is passed in from computed results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 11})
BLUE, GREEN, RED, ORANGE = "#4C8EC1", "#55B159", "#E06666", "#FF9A3C"


def _short(name):
    return (name.replace("Logistic Regression", "LogReg").replace("Random Forest", "RF")
                .replace("XGBoost", "XGB").replace(" + ", "+\n"))


def fig1_model_comparison(table, models, path):
    t = table.set_index("Model").loc[models]
    colors = [GREEN if "SMOTE" in m else BLUE for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, col, fmt, top, label, title in [
        (axes[0], "Accuracy", "{:.1f}%", 100, "Accuracy (%)", "Model Accuracy Comparison"),
        (axes[1], "MacroF1", "{:.3f}", 1.0, "Macro F1 Score", "Model Macro F1 Score Comparison")]:
        bars = ax.bar([_short(m) for m in models], t[col], color=colors, edgecolor="black")
        for bar, v in zip(bars, t[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + top * 0.01, fmt.format(v), ha="center", fontsize=10)
        ax.set_ylim(0, top); ax.set_ylabel(label, fontweight="bold")
        ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
    fig.savefig(path); plt.close(fig)


def fig2_smote_impact(table, pairs, n_before, n_after, path):
    """pairs: list of (label, baseline model name, SMOTE model name)."""
    acc = table.set_index("Model")["Accuracy"]
    before = [acc[p[1]] for p in pairs]; after = [acc[p[2]] for p in pairs]
    x = np.arange(len(pairs)); w = 0.35
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for vals, off, lab, col in [(before, -w / 2, "Before SMOTE", RED), (after, w / 2, "After SMOTE", GREEN)]:
        bars = ax.bar(x + off, vals, w, label=lab, color=col, edgecolor="black")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.1f}%",
                    ha="center", fontweight="bold")
    for i, (b, a) in enumerate(zip(before, after)):
        ax.annotate(f"{a - b:+.1f} pp", xy=(i, max(a, b) + 6), ha="center", color="blue", fontweight="bold",
                    bbox=dict(boxstyle="round", fc="white", ec="black"))
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in pairs]); ax.set_ylim(0, 105)
    ax.set_xlabel("Model", fontweight="bold"); ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Impact of SMOTE on Model Performance", fontweight="bold"); ax.legend(loc="lower right")
    ax.text(0.01, 0.01, f"Before: original test set (n={n_before}).  After: SMOTE-before-split test set (n={n_after}).",
            transform=ax.transAxes, fontsize=8, style="italic")
    fig.savefig(path); plt.close(fig)


def fig3_confusion_matrices(results, models, class_names, path):
    k = len(class_names)
    fig, axes = plt.subplots(1, len(models), figsize=(5.3 * len(models), 4.8))
    for ax, m, cmap in zip(axes, models, ["Blues", "Greens", "Oranges"]):
        y_true, y_pred = results[m]
        cm = confusion_matrix(y_true, y_pred, labels=range(k))
        ax.imshow(cm, cmap=cmap)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels(class_names); ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label", fontweight="bold"); ax.set_title(m, fontweight="bold")
    axes[0].set_ylabel("True Label", fontweight="bold")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig4_per_class(per_class, model_name, path):
    x = np.arange(len(per_class)); w = 0.26
    fig, ax = plt.subplots(figsize=(11, 6))
    for k, (col, color, label) in enumerate([("Precision", GREEN, "Precision"), ("Recall", BLUE, "Recall"),
                                             ("F1", ORANGE, "F1-Score")]):
        bars = ax.bar(x + (k - 1) * w, per_class[col], w, label=label, color=color)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.2f}",
                    ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(per_class["Phase"]); ax.set_ylim(0, 1.1)
    ax.set_xlabel("Phase Class", fontweight="bold"); ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(f"Per-Class Performance Metrics ({model_name})", fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.savefig(path); plt.close(fig)


def fig5_feature_importance(model, feature_names, model_name, path, top=15):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values * 100, color=BLUE)
    ax.set_xlabel("Importance (%) — mean decrease in Gini impurity")
    ax.set_title(f"Feature Importance ({model_name})", fontweight="bold")
    fig.savefig(path); plt.close(fig)
    return imp.sort_values(ascending=False)


def eda_figures(df, class_map, fig_dir):
    desc = {"VEC": "VEC", "dHmix": "ΔH_mix", "dSmix": "ΔS_mix", "Atom.Size.Diff": "δ",
            "Elect.Diff": "Δχ", "Num_of_Elem": "Number of elements"}
    d = df.assign(Phase=df["Phases"].map(class_map))
    order = list(class_map.values())

    counts = d["Phase"].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=BLUE, edgecolor="black")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, str(v), ha="center")
    ax.set_ylabel("Number of alloys"); ax.set_title(f"Phase distribution (as-cast, n={len(d)})", fontweight="bold")
    fig.savefig(fig_dir / "eda_class_distribution.png"); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, col in zip(axes.flat, desc):
        for ph in order:
            v = d.loc[d["Phase"] == ph, col].dropna()
            if v.nunique() > 1:
                v.plot(kind="density", ax=ax, label=ph)
        ax.set_xlabel(desc[col]); ax.set_ylabel("Density")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Descriptor distributions by phase", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_kde_descriptors.png"); plt.close(fig)

    corr = d[list(desc)].rename(columns=desc).corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right"); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Pearson correlation of descriptors", fontweight="bold")
    fig.savefig(fig_dir / "eda_correlation.png"); plt.close(fig)
