import torch
import os

# --- Hardware Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0  # 0 is required for Windows stability

# --- Paths ---
# Calculates absolute path to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')

# --- Hyperparameters ---
IMG_SIZE = 150
BATCH_SIZE = 32
NUM_CLASSES = 6
LEARNING_RATE = 0.001
EPOCHS = 20
PATIENCE = 3  # Early stopping limit

# --- Kaggle Credentials ---
# TODO: Enter your actual credentials here
KAGGLE_USERNAME = "shostaks"
KAGGLE_KEY = "KGAT_e2e5c9cec1373d0a3afd50373c9317d9"