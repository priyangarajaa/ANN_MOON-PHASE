"""
config.py
---------
Central configuration for the ANN Make Moons project.
Every module imports its default values from here.
"""

import os
from pathlib import Path

# Hide TensorFlow's verbose C++ startup logs (warnings and errors still show)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create the folders automatically if they don't exist
for folder in (MODELS_DIR, OUTPUTS_DIR):
    folder.mkdir(exist_ok=True)

MODEL_PATH = MODELS_DIR / "ann_model.keras"   # trained ANN
SCALER_PATH = MODELS_DIR / "scaler.pkl"       # fitted StandardScaler

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
RANDOM_STATE = 42   # same seed -> same dataset and split every run

# ------------------------------------------------------------------
# Module 1: Dataset generation
# ------------------------------------------------------------------
DEFAULT_N_SAMPLES = 1000
MIN_N_SAMPLES = 100
MAX_N_SAMPLES = 5000

DEFAULT_NOISE = 0.20
MIN_NOISE = 0.0
MAX_NOISE = 0.5

# ------------------------------------------------------------------
# Module 2: Preprocessing
# ------------------------------------------------------------------
DEFAULT_TEST_SIZE = 0.20         # 20% of data held out for testing
VALIDATION_SPLIT = 0.20          # 20% of training data used for validation

# ------------------------------------------------------------------
# Module 3: ANN architecture
# ------------------------------------------------------------------
INPUT_DIM = 2                    # make_moons has 2 features (X1, X2)
DEFAULT_HIDDEN_LAYERS = [16, 8]  # neurons in each hidden layer
HIDDEN_ACTIVATION = "relu"
OUTPUT_ACTIVATION = "sigmoid"

# ------------------------------------------------------------------
# Module 4: Training
# ------------------------------------------------------------------
DEFAULT_LEARNING_RATE = 0.01     # a bit higher than Adam's 0.001 default -> faster learning on this small dataset
DEFAULT_EPOCHS = 100
MIN_EPOCHS = 10
MAX_EPOCHS = 500
DEFAULT_BATCH_SIZE = 32

# ------------------------------------------------------------------
# Prediction / Visualization
# ------------------------------------------------------------------
CLASSIFICATION_THRESHOLD = 0.5   # probability >= 0.5 -> Class 1
MESH_STEP = 0.02                 # grid resolution for the decision boundary
CLASS_NAMES = ["Class 0", "Class 1"]
CLASS_COLORS = ["#2563eb", "#f97316"]   # blue, orange
