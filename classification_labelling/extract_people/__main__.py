from pathlib import Path

from classification_labelling.config import LOCAL_DET_DATA_DIR, LOCAL_CLS_DATA_DIR
from classification_labelling.utils import load_config, setup_logging

script_name = Path(__file__).parent.name
logger = setup_logging(script_name, LOCAL_CLS_DATA_DIR)

from classification_labelling.extract_people import (
    PeopleExtractionContext,
    extract_people,
)

logger.info("Starting cyclist extraction pipeline")

# Get script specific configs
CONFIG_PATH = Path(__file__).parent.resolve() / "config.yaml"

logger.info(f"Loading config from: {CONFIG_PATH}")
script_config = load_config(CONFIG_PATH)

required_keys = [
    "dataset_folder",
    "output_folder",
    "polygons_json_filename",
    "motorcycle_iou_threshold",
    "minimum_side",
    "det_padding"
]
missing_keys = [key for key in required_keys if key not in script_config]
if missing_keys:
    logger.error(f"Missing required config keys: {missing_keys}")
    raise ValueError(f"Missing required config keys: {missing_keys}")

POLYGONS_JSON_PATH = Path(__file__).parent.resolve() / script_config["polygons_json_filename"]

MOTORCYCLE_IOU_THRESHOLD = script_config["motorcycle_iou_threshold"]
MINIMUM_SIDE = script_config["minimum_side"]
DET_PADDING = script_config["det_padding"]

DATASET_FOLDER = script_config["dataset_folder"]
OUTPUT_FOLDER = script_config["output_folder"]

logger.info(f"Input main directory: {DATASET_FOLDER}")
logger.info(f"Output main directory: {OUTPUT_FOLDER}")

# Select initial labelling batch
context = PeopleExtractionContext(
    det_data_dir=LOCAL_DET_DATA_DIR,
    cls_data_dir=LOCAL_CLS_DATA_DIR,
    dataset_folder=DATASET_FOLDER,
    output_folder=OUTPUT_FOLDER,
    polygons_json_path=POLYGONS_JSON_PATH,
    motorcycle_iou_threshold=MOTORCYCLE_IOU_THRESHOLD,
    minimum_side=MINIMUM_SIDE,
    det_padding=DET_PADDING
)

# Task main function
extract_people(context)
