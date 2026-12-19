"""Model definitions and training."""
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

import config as C

RS = C.RANDOM_STATE


def baseline_models():
    """Models trained on the real (non-oversampled) split.

    Value is (estimator, which feature matrix to use): 'imp' = scaled + imputed,
    'raw' = scaled only (tree models in the original notebook handled NaN themselves).
    """
    return {
        "Logistic Regression": (OneVsRestClassifier(LogisticRegression(solver="liblinear")), "imp"),
        "Random Forest": (RandomForestClassifier(**C.RF_TUNED, random_state=RS), "raw"),
        "CatBoost": (CatBoostClassifier(**C.CATBOOST_TUNED, random_seed=RS, verbose=0), "raw"),
        "XGBoost": (XGBClassifier(**C.XGBOOST, random_state=RS), "imp"),
        "MLP": (MLPClassifier(**C.MLP, random_state=RS), "imp"),
    }


def smote_models():
    """Models trained on the SMOTE-before-split data."""
    return {
        "RF + SMOTE": RandomForestClassifier(random_state=RS),
        "XGBoost + SMOTE": XGBClassifier(**C.XGBOOST, random_state=RS),
        "MLP + SMOTE": MLPClassifier(**C.MLP, random_state=RS),
    }


def fit_predict(model, X_train, y_train, X_test):
    model.fit(X_train, y_train)
    return model, model.predict(X_test).ravel().astype(int)
