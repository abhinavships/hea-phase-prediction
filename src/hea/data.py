"""Loading, filtering, splitting and the SMOTE flow."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE

import config as C


def load_dataset(path=C.DATA_FILE):
    """Load the Machaka HEA dataset, de-duplicate on alloy name, keep as-cast alloys.

    Returns X (all numeric columns except the target), y (integer labels),
    class display names in label order, and the filtered DataFrame.
    """
    df = pd.read_csv(path, encoding="latin1")
    raw_rows = len(df)
    df = df.drop_duplicates(subset=[C.DUPLICATE_KEY])
    df = df[df["Sythesis_Route"] == C.SYNTHESIS_ROUTE].drop(columns=["Sythesis_Route"])

    model_df = df.drop(columns=C.ID_COLUMNS)
    encoder = LabelEncoder()
    y = encoder.fit_transform(model_df[C.TARGET])
    X = model_df.select_dtypes(include=np.number).drop(columns=[C.TARGET], errors="ignore")
    class_names = [C.CLASS_NAMES[c] for c in encoder.classes_]
    info = dict(raw_rows=raw_rows, alloys=len(df), n_features=X.shape[1])
    return X, y, class_names, df, info


def baseline_split(X, y):
    """Unstratified 70:30 split, scaler and mean-imputer fitted on the training part."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    imputer = SimpleImputer(strategy="mean").fit(X_tr_s)
    return dict(X_train=X_tr_s, X_test=X_te_s,
                X_train_imp=imputer.transform(X_tr_s), X_test_imp=imputer.transform(X_te_s),
                y_train=y_tr, y_test=y_te, feature_names=list(X.columns))


def smote_before_split(X, y):
    """SMOTE flow used for the '+SMOTE' models: mean imputation and SMOTE on the dataset,
    followed by a 70:30 split and scaling."""
    imputer = SimpleImputer(strategy="mean")   # drops columns that are entirely empty
    X_imp = imputer.fit_transform(X)
    X_sm, y_sm = SMOTE(random_state=C.RANDOM_STATE).fit_resample(X_imp, y)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sm, y_sm, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    scaler = StandardScaler().fit(X_tr)
    return dict(X_train=scaler.transform(X_tr), X_test=scaler.transform(X_te),
                y_train=y_tr, y_test=y_te, n_original=len(y), n_resampled=len(y_sm),
                feature_names=list(imputer.get_feature_names_out()))
