"""Central configuration: paths, seeds and model hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "HEA_Phase_DataSet_v1d.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"

RANDOM_STATE = 42
TEST_SIZE = 0.30

# Dataset filtering
DUPLICATE_KEY = "Alloy "          # note trailing space in the source CSV
SYNTHESIS_ROUTE = "AC"            # as-cast only
ID_COLUMNS = ["Alloy ID", "Alloy ", "References"]   # dropped; every other numeric column is a feature
TARGET = "Phases"

# Display names for the four labels present in the dataset
CLASS_NAMES = {"BCC_SS": "BCC", "FCC_PLUS_BCC": "FCC+BCC", "FCC_SS": "FCC", "Im": "IM"}

# Hyperparameters (fixed values from the original notebook's grid searches)
RF_TUNED = dict(max_depth=8, max_features=2, min_samples_split=5, n_estimators=10)
CATBOOST_TUNED = dict(iterations=500, learning_rate=0.01, depth=5)
XGBOOST = dict(n_estimators=100, learning_rate=0.1, max_depth=5, eval_metric="mlogloss")
MLP = dict(hidden_layer_sizes=(100, 50), activation="relu", solver="adam", max_iter=1000)
