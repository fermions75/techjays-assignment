"""Central configuration — the single source of truth shared by every module."""
from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MENU_FILE = DATA_DIR / "menu.json"
INGREDIENTS_FILE = DATA_DIR / "ingredients.json"
STAFF_FILE = DATA_DIR / "staff_roles.json"
HISTORY_FILE = DATA_DIR / "history.csv"
MODEL_STATE_FILE = OUTPUT_DIR / "model_state.json"

# --- operating hours -------------------------------------------------------
OPEN_HOUR = 11
CLOSE_HOUR = 23                      # exclusive; last hourly slot starts at 22:00
HOURS = list(range(OPEN_HOUR, CLOSE_HOUR))   # 11..22  -> 12 hourly slots

# --- calendar --------------------------------------------------------------
WEEKEND_WEEKDAYS = {5, 6}           # Python date.weekday(): Mon=0 .. Sun=6
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# --- learner hyper-parameters ---------------------------------------------
# Update rule:  w <- w + eta_t * error * x      (LMS / Widrow-Hoff)
# Decaying rate: eta_t = LEARNING_RATE / (1 + LEARNING_RATE_DECAY * t)
# (Robbins-Monro: fast early learning, quiet convergence late.)
LEARNING_RATE = 0.12
LEARNING_RATE_DECAY = 0.001

# --- misc ------------------------------------------------------------------
DEFAULT_SEED = 42
PREFILL_COVERS = 250                # neutral guess used to warm-start inventory
