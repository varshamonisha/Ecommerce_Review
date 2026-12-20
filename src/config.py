
from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset directories
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Other project directories
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

# Create directories if they don't exist
for folder in [
    RAW_DIR,
    PROCESSED_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    REPORT_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

print("Project configuration loaded successfully!")
