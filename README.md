# Classification Dataset Labelling

Dataset preparation pipeline for training image classification models from detection datasets.

> **Part of the [Cyclist Census](https://github.com/jcruz-ferreyra/cyclist-census) research project** - See the main repository for methodology, results, and the complete development pipeline.

<br>

## Overview

Extracts and organizes image crops from object detection datasets for classification tasks. Focuses on extracting people detections with spatial filtering and automatic motorcyclist separation. Designed to create balanced, clean classification datasets from existing detection annotations.

### Capabilities

- **People extraction**: Extract person crops from detection datasets with configurable padding
- **Spatial filtering**: Use polygon zones to filter detections to regions of interest
- **Motorcyclist separation**: Automatically separate people on motorcycles using IoU-based detection
- **Size filtering**: Skip detections below minimum size threshold for quality control
- **Video-based processing**: Process datasets video-by-video to manage memory with large collections
- **Batch organization**: Automatic directory structure for different classification categories

### Output

- **Person crops** - Individual images of detected people organized by category
- **Motorcyclist crops** - Separate folder for people detected on motorcycles
- **Organized structure** - Ready for manual labeling or direct classification training

<br>

## Installation

### Prerequisites
   - Python 3.11+
   - Poetry (for dependency management)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/jcruz-ferreyra/classification-labelling.git
   cd classification-labelling
   ```

2. **Install dependencies**
   ```bash
   poetry install
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your paths
   ```
   
   **Required variables:**
   ```bash
   LOCAL_DIR=/path/to/local/storage          # Local storage root directory
   DET_DATA_FOLDER=data/detection            # Detection data folder (relative to LOCAL_DIR)
   CLS_DATA_FOLDER=data/classification       # Classification data folder (relative to LOCAL_DIR)
   MODELS_FOLDER=models/detection            # Models folder (relative to LOCAL_DIR)
   ```
   
   The script will automatically construct paths:
   - `DET_DATA_DIR = LOCAL_DIR / DET_DATA_FOLDER` (source detection datasets)
   - `CLS_DATA_DIR = LOCAL_DIR / CLS_DATA_FOLDER` (output classification datasets)
   - `MODELS_DIR = LOCAL_DIR / MODELS_FOLDER` (model weights if needed)

4. **Prepare your data**
   
   Organize detection datasets in Pascal VOC format (see [`detection_labelling`](https://github.com/jcruz-ferreyra/detection-labelling) repository):
   
   ```
   data/detection/
   └── raw/
       └── dataset_name/
           ├── images/
           │   └── *.jpg
           └── annotations_oob/
               └── *.xml  # Pascal VOC format
   ```
   
   **Expected structure from detection_labelling output**:
   - `images/` - Contains extracted frames (e.g., `camera_id_date_num_frame.jpg`)
   - `annotations_oob/` - Contains corresponding Pascal VOC annotations (.xml files)

<br>

## Quick Start

### Task 1: [Extract People](classification_labelling/extract_people)

Extracts person crops from detection datasets with spatial filtering and automatic motorcyclist separation.

**Configuration**:

Processing Configuration ([`config.yaml`](classification_labelling/extract_people/config.yaml))

YAML file defining dataset paths, spatial filtering, and extraction parameters:

```yaml
# Input/Output
dataset_folder: path/to/detection/dataset/  # Detection dataset in Pascal VOC format (relative to DET_DATA_DIR)
output_folder: path/to/output/folder/       # Directory for extracted crops (relative to CLS_DATA_DIR)

# Spatial Filtering
polygons_json_filename: polygon_zones.json  # Polygon zones for spatial filtering (relative to script location)

# Motorcyclist Separation
motorcycle_iou_threshold: 0.1               # IoU threshold for detecting people on motorcycles (default: 0.1)

# Quality Filtering
minimum_side: 50                            # Minimum detection side length in pixels (default: 50)

# Crop Padding
det_padding: 2                              # Padding around detection bbox in pixels (default: 2)
```

For a complete reference with all available options and detailed comments, see [`config_full.yaml`](classification_labelling/extract_people/config_full.yaml).

**Polygon Zones Configuration** (`polygon_zones.json`)

JSON file defining regions of interest for each camera/video, placed in the script directory. Each entry maps a video ID to a polygon boundary:

```json
{
  "camera_id_1": [[0, 305], [703, 305], [703, 575], [0, 575]],
  "camera_id_2": [[0, 420], [703, 420], [703, 575], [0, 575]],
  ...
}
```

**Note**: Only detections within these polygons will be extracted (typically used to filter people closer to the camera for better crop quality).

**Run**:
```bash
poetry run python -m classification_labelling.extract_people
```

**Output** (saved to `output_folder`):
- `people/` - Person crops that don't intersect with motorcycles
  - `{camera_id}_{date}_{num}_{frame}_{detection_idx}.jpg`
- `motorcyclists/` - Person crops that intersect with motorcycle detections (IoU > threshold)
  - `{camera_id}_{date}_{num}_{frame}_{detection_idx}.jpg`
- Processing logs show extraction statistics per video (detections processed, crops saved, filtered)

## Structure

### Task Architecture

Each task within `classification_labelling` folder follows a consistent structure:

```
extract_people/
├── __init__.py                 # Package initialization
├── __main__.py                 # Entry point - handles CLI and orchestration
├── config_full.yaml            # Complete configuration reference
├── config.yaml                 # Processing configuration (user's working copy)
├── types.py                    # Context dataclass definition
├── people_extraction.py        # Core processing logic (called from __main__.py)
└── *.py                        # Modular helper functions (called from people_extraction.py)
```

**Context Pattern**:

All tasks use a context object to eliminate parameter passing complexity:

```python
@dataclass
class PeopleExtractionContext:
    det_data_dir: Path
    cls_data_dir: Path

    dataset_folder: str
    output_folder: str

    polygons_json_path: Path
   ...
```

This pattern provides:
- Centralized configuration and state
- Automated path computation using `@property` decorators
- Initial validation using `__post_init__` method
- Intelligent defaults for missing optional configurations

<br>

## How It Works

### Task 1: [Extract People](classification_labelling/extract_people)

Extracts person crops from detection datasets with spatial filtering and automatic motorcyclist separation.

<details>
<summary><b>Details</b></summary>
<br>

**Processing Pipeline**:

1. **Dataset Organization**
   - Group image files by video ID for batch processing
   - Load camera-specific polygon zones from JSON configuration
   - Process each video separately to manage memory with large datasets

2. **Video-Level Processing**
   - Copy video-specific images and annotations to temporary workspace
   - Load detection dataset from temporary directory using supervision
   - Retrieve polygon zone for current video/camera ID

3. **Person Detection Filtering**
   - Filter detections to only those within polygon zone (spatial filtering)
   - Extract person class detections from filtered results
   - Skip frame if no person detections found

4. **Motorcyclist Detection**
   - Extract motorcycle class detections from filtered results
   - Calculate IoU between each person and all motorcycles
   - Mark persons as motorcyclists if IoU > threshold (default: 0.1)

5. **Quality Filtering & Crop Extraction**
   - Calculate bounding box dimensions for each person
   - Skip detections where shortest side < minimum_side (default: 50px)
   - Apply padding around bbox (default: 2px)
   - Save crop to `people/` or `motorcyclists/` directory based on motorcycle intersection

6. **Cleanup & Continue**
   - Remove temporary directory for current video
   - Free memory and proceed to next video

**Key Features**:

- **Spatial filtering**: Polygon zones limit extraction to regions of interest (typically closer to camera for better quality)
- **Automatic separation**: IoU-based detection identifies people on motorcycles without manual labeling
- **Quality control**: Minimum size threshold ensures crops are usable for classification
- **Memory efficiency**: Video-by-video processing handles datasets with thousands of images
- **Filename preservation**: Output filenames maintain video/frame identifiers for traceability

</details>

<br>

## Additional Resources

For complete methodology, research context, and the full development pipeline, see the main **[Cyclist Census](https://github.com/jcruz-ferreyra/cyclist-census)** repository.

### Related Repositories

- **[detection_labelling](https://github.com/jcruz-ferreyra/detection-labelling)** - Dataset preparation for object detection models
- **[detection_training](https://github.com/jcruz-ferreyra/detection-training)** - YOLO/RFDETR model training pipeline
- **[classification_labelling](https://github.com/jcruz-ferreyra/classification-labelling)** - Dataset preparation for gender classification
- **[classification_training](https://github.com/jcruz-ferreyra/classification-training)** - CNN classifier training with Optuna optimization

### Support

For questions or issues:
- **GitHub Issues**: [cctv-inference/issues](https://github.com/jcruz-ferreyra/classification-labelling/issues)

### Citation

If you use this tool in your research, please cite:
```bibtex
@software{cyclist_census2025,
  title={Cyclist Census: Automated Demographic Analysis from CCTV},
  author={Ferreyra, Juan Cruz},
  institution={Universidad de Buenos Aires},
  year={2025},
  url={https://github.com/jcruz-ferreyra/cyclist_census}
}
```

### License

MIT License - see [LICENSE](LICENSE) file for details.





