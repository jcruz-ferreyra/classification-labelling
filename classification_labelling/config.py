import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get the HOME and DATA paths from the .env file and convert to a Path object
HOME_DIR = Path(os.getenv("HOME_DIR")).resolve()
LOCAL_DIR = Path(os.getenv("LOCAL_DIR")).resolve()

DET_DATA_FOLDER = Path(os.getenv("DET_DATA_FOLDER"))
CLS_DATA_FOLDER = Path(os.getenv("CLS_DATA_FOLDER"))
MODELS_FOLDER = Path(os.getenv("MODELS_FOLDER"))

LOCAL_DET_DATA_DIR = LOCAL_DIR / DET_DATA_FOLDER
LOCAL_CLS_DATA_DIR = LOCAL_DIR / CLS_DATA_FOLDER
LOCAL_MODELS_DIR = LOCAL_DIR / MODELS_FOLDER

for x in ["HOME_DIR", "LOCAL_DIR"]:
    path = locals()[x]
    if not path.exists():
        raise ValueError(f"{x} path '{path}' from .env does not exist.")

# Prepare Drive paths, and check correct access to them
DRIVE_DIR = os.getenv("DRIVE_DIR")

if DRIVE_DIR is not None and Path(DRIVE_DIR).exists():
    DRIVE_DIR = Path(DRIVE_DIR).resolve()

    DRIVE_DET_DATA_DIR = DRIVE_DIR / DET_DATA_FOLDER
    DRIVE_CLS_DATA_DIR = DRIVE_DIR / CLS_DATA_FOLDER
    DRIVE_MODELS_DIR = DRIVE_DIR / MODELS_FOLDER

else:
    DRIVE_DET_DATA_DIR = None
    DRIVE_CLS_DATA_DIR = None
    DRIVE_MODELS_DIR = None
