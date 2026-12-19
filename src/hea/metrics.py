"""Metric tables computed from predictions."""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def performance_table(results):
    """results: dict name -> (y_true, y_pred). Returns one row per model."""
    rows = []
    for name, (y_true, y_pred) in results.items():
        rows.append(dict(Model=name, n_test=len(y_true), Correct=int((y_true == y_pred).sum()),
                         Accuracy=accuracy_score(y_true, y_pred) * 100,
                         MacroF1=f1_score(y_true, y_pred, average="macro"),
                         WeightedF1=f1_score(y_true, y_pred, average="weighted")))
    return pd.DataFrame(rows)


def per_class_table(y_true, y_pred, class_names):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    return pd.DataFrame({"Phase": class_names, "Precision": p, "Recall": r, "F1": f, "Support": s})
