import json
import logging
from pathlib import Path
import shutil
from typing import Dict, List, Optional

import cv2
import numpy as np
import supervision as sv

from .types import PeopleExtractionContext

logger = logging.getLogger(__name__)


def _get_video_ids_with_files(ctx: PeopleExtractionContext) -> Dict[str, List[str]]:
    """Extract unique video IDs with their corresponding filenames."""
    logger.info("Extracting unique video IDs and filenames")

    images_dir = ctx.det_dataset_dir / "images"
    video_files = {}

    for img_path in images_dir.iterdir():
        if img_path.is_file() and img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            parts = img_path.stem.split("_")

            if len(parts) >= 2:
                video_id = "_".join(parts[:-1])

                if video_id not in video_files:
                    video_files[video_id] = []
                video_files[video_id].append(img_path.name)

    # Filter out files containing "domo" from each video's file list
    for video_id in video_files:
        video_files[video_id] = [x for x in video_files[video_id] if "domo" not in x]

    logger.info(f"Found {len(video_files)} unique video IDs to process")

    for video_id, files in video_files.items():
        logger.debug(f"Video {video_id}: {len(files)} files")

    return video_files


def _get_polygons_from_json(
    ctx: PeopleExtractionContext,
) -> Dict[str, sv.PolygonZone]:
    """Load parking polygons from a JSON file and create PolygonZone objects per camera."""
    logger.info(f"Loading parking zone polygons from: {ctx.polygons_json_path}")

    try:
        with open(ctx.polygons_json_path, "r") as f:
            camera_coords = json.load(f)
        logger.info(f"Successfully loaded polygons from {ctx.polygons_json_path}")
    except FileNotFoundError:
        logger.error(f"Polygons file not found at {ctx.polygons_json_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing JSON polygons file: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error reading polygons file: {e}")
        raise

    camera_polygons = {}
    anchors = [sv.Position.CENTER]

    for camera, coords in camera_coords.items():
        if not coords or len(coords) < 3:
            logger.warning(f"Invalid polygon for camera {camera}: {coords}")
            continue

        try:
            polygon = sv.PolygonZone(polygon=np.array(coords), triggering_anchors=anchors)
            camera_polygons[camera] = polygon
        except Exception as e:
            logger.warning(f"Failed to create polygon for camera {camera}: {e}")
            continue

    logger.info(f"Created polygon zones for {len(camera_polygons)} cameras")
    return camera_polygons


def _copy_data_to_temp_dir(
    ctx: PeopleExtractionContext, video_id: str, filenames: List[str]
) -> None:
    """Move video's images and annotations to temp directories."""
    logger.info(f"Moving {len(filenames)} files for video {video_id} to temp directories")

    # Create temp directories
    temp_images_dir = ctx.det_dataset_dir / "images" / "temp"
    temp_annotations_dir = ctx.det_dataset_dir / "annotations_oob" / "temp"

    if temp_images_dir.exists():
        shutil.rmtree(temp_images_dir)
    if temp_annotations_dir.exists():
        shutil.rmtree(temp_annotations_dir)

    temp_images_dir.mkdir(parents=True)
    temp_annotations_dir.mkdir(parents=True)

    # Move files
    copied_images = 0
    copied_annotations = 0

    for filename in filenames:
        src_img = ctx.det_dataset_dir / "images" / filename
        if src_img.exists():
            dst_img = temp_images_dir / filename
            shutil.copy2(str(src_img), str(dst_img))
            copied_images += 1

        # Move annotation file
        filename_stem = Path(filename).stem
        src_ann = ctx.det_dataset_dir / "annotations_oob" / f"{filename_stem}.xml"
        if src_ann.exists():
            dst_ann = temp_annotations_dir / f"{filename_stem}.xml"
            shutil.copy2(str(src_ann), str(dst_ann))
            copied_annotations += 1

    logger.info(
        f"Copied {copied_images} images and {copied_annotations} annotations to temp directories"
    )


def _load_dataset_as_supervision(ctx: PeopleExtractionContext) -> sv.DetectionDataset:
    """Load the dataset using Supervision from Pascal VOC format."""
    logger.info(f"Loading dataset from: {ctx.det_dataset_dir}")

    try:
        ds = sv.DetectionDataset.from_pascal_voc(
            images_directory_path=ctx.det_dataset_dir / "images" / "temp",
            annotations_directory_path=ctx.det_dataset_dir / "annotations_oob" / "temp",
        )
        logger.info(f"Loaded dataset with {len(ds)} samples")
        return ds

    except Exception as e:
        logger.error(f"Failed to load dataset from {ctx.det_dataset_dir}: {e}")
        raise


def _get_polygon_for_video_id(
    camera_polygon: Dict["str", sv.PolygonZone], video_id: str
) -> Optional[sv.PolygonZone]:
    logger.debug(f"Retrieving polygon for: {video_id}")

    parts = video_id.split("_")

    if len(parts) < 4:
        logger.error(f"Filename stem '{video_id}' does not contain expected parts.")
        return None

    camera_id = "_".join(parts[:3])
    date = parts[3]

    # Try camera_id first, then camera_id_date
    if camera_id in camera_polygon:
        return camera_polygon[camera_id]

    camera_id_date = f"{camera_id}_{date}"
    if camera_id_date in camera_polygon:
        return camera_polygon[camera_id_date]

    logger.debug(f"No polygons found for '{camera_id}' or '{camera_id_date}'")
    return None


def _filter_detections_in_polygon(ann: sv.Detections, polygon: sv.PolygonZone) -> sv.Detections:
    """Filter detections to only those within the polygon zone."""
    if polygon is None:
        return ann

    is_in_polygon = polygon.trigger(detections=ann)
    return ann[is_in_polygon]


def _get_class_detections(
    ann: sv.Detections, ds: sv.DetectionDataset, class_name: str
) -> sv.Detections:
    """Filter detections for a specific class."""
    if class_name not in ds.classes:
        logger.debug(f"Class '{class_name}' not found in dataset classes: {ds.classes}")
        return sv.Detections.empty()

    class_id = ds.classes.index(class_name)
    is_target_class = ann.class_id == class_id
    return ann[is_target_class]


def _check_bbox_intersections(
    people_detections: sv.Detections,
    motorcycle_detections: sv.Detections,
    iou_threshold: float = 0.1,
) -> np.ndarray:
    """
    Check which person detections intersect with motorcycle detections.
    """
    if len(people_detections) == 0:
        return np.array([], dtype=bool)

    if len(motorcycle_detections) == 0:
        return np.array([False] * len(people_detections), dtype=bool)

    # Get bounding boxes in (x_min, y_min, x_max, y_max) format
    person_boxes = people_detections.xyxy  # Already in correct format
    motorcycle_boxes = motorcycle_detections.xyxy

    # Compute IoU matrix: shape (n_persons, n_motorcycles)
    iou_matrix = sv.box_iou_batch(person_boxes, motorcycle_boxes)

    # Check if any person has IoU > threshold with any motorcycle
    # Max IoU per person across all motorcycles
    max_iou_per_person = np.max(iou_matrix, axis=1)

    # Return boolean array indicating intersection
    intersects_motorcycle = max_iou_per_person > iou_threshold

    return intersects_motorcycle


def _save_person_fragment(
    img: np.ndarray,
    person_bbox: np.ndarray,
    output_dir: Path,
    filename_stem: str,
    detection_idx: int,
    ctx: PeopleExtractionContext,
) -> None:
    """Save a person detection fragment to specified directory."""
    x1, y1, x2, y2 = person_bbox.astype(int)

    h, w = img.shape[:2]

    # Apply padding
    x1_pad = max(0, x1 - ctx.det_padding)
    y1_pad = max(0, y1 - 2 * ctx.det_padding)
    x2_pad = min(w, x2 + ctx.det_padding)
    y2_pad = min(h, y2 + ctx.det_padding)

    # Extract image fragment
    fragment = img[y1_pad:y2_pad, x1_pad:x2_pad]

    if fragment.size == 0:
        logger.warning(f"Empty fragment for {filename_stem}, detection {detection_idx}")
        return

    # Create output filename and path
    output_filename = f"{filename_stem}_{detection_idx:02d}.png"
    output_path = output_dir / output_filename

    # Save fragment
    try:
        cv2.imwrite(str(output_path), fragment)
        logger.debug(f"Saved person fragment: {output_path}")

    except Exception as e:
        logger.error(f"Failed to save fragment {output_filename}: {e}")


def _extract_people(
    ctx: PeopleExtractionContext, ds: sv.DetectionDataset, polygon: sv.PolygonZone
) -> None:
    """Extract people image fragments from detection dataset."""

    main_dir = ctx.cls_output_dir / "people"
    motorcyclists_dir = ctx.cls_output_dir / "motorcyclists"

    main_dir.mkdir(parents=True, exist_ok=True)
    motorcyclists_dir.mkdir(parents=True, exist_ok=True)

    for img_path, img, ann in ds:
        filename_stem = Path(img_path).stem
        logger.debug(f"Looking for people in frame {filename_stem}")

        relevant_detections = _filter_detections_in_polygon(ann, polygon)

        # Get person detections
        people_detections = _get_class_detections(relevant_detections, ds, "person")
        if len(people_detections) == 0:
            continue

        # Get motorcycle detections and check intersection with persons
        motorcycle_detections = _get_class_detections(relevant_detections, ds, "motorcycle")

        intersects_motorcycle = np.array([False] * len(people_detections))
        if len(motorcycle_detections) > 0:
            intersects_motorcycle = _check_bbox_intersections(
                people_detections, motorcycle_detections, ctx.motorcycle_iou_threshold
            )

        for i, (xyxy, _, _, _, _, _) in enumerate(people_detections):
            x1, y1, x2, y2 = map(int, xyxy)
            width = x2 - x1
            height = y2 - y1
            shortest_side = min(width, height)

            # Skip if too small
            if shortest_side < ctx.minimum_side:
                continue

            output_dir = motorcyclists_dir if intersects_motorcycle[i] else main_dir

            _save_person_fragment(
                img=img,
                person_bbox=xyxy,  # Get first (and only) bbox
                output_dir=output_dir,
                filename_stem=filename_stem,
                detection_idx=i,
                ctx=ctx,
            )


def _remove_temp_dir(ctx: PeopleExtractionContext) -> None:
    """Remove temporary directories and their contents."""
    logger.debug("Cleaning up temporary directories")

    temp_images_dir = ctx.det_dataset_dir / "images" / "temp"
    temp_annotations_dir = ctx.det_dataset_dir / "annotations_oob" / "temp"

    for temp_dir in [temp_images_dir, temp_annotations_dir]:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            logger.debug(f"Removed temp directory: {temp_dir}")
        else:
            logger.debug(f"Temp directory not found: {temp_dir}")

    logger.debug("Temporary directories cleanup completed")


def extract_people(ctx: PeopleExtractionContext) -> None:
    """Extract people image fragments from detection dataset using spatial filtering.

    Args:
        ctx: Context containing paths, model info, and extraction parameters
    """
    logger.info("Starting people extraction process")

    # Group image files by video ID for batch processing
    video_files = _get_video_ids_with_files(ctx)

    # Load camera-specific polygon zones for spatial filtering
    camera_polygon = _get_polygons_from_json(ctx)

    # Process each video separately to manage memory usage
    for video_id, filenames in video_files.items():
        logger.info(f"Processing video: {video_id} ({len(filenames)} files)")

        # Copy video-specific data to temporary workspace
        _copy_data_to_temp_dir(ctx, video_id, filenames)

        # Load detection dataset from temporary directory
        ds = _load_dataset_as_supervision(ctx)

        # Get polygon zone for current video/camera
        polygon = _get_polygon_for_video_id(camera_polygon, video_id)

        # Extract people fragments with spatial filtering
        _extract_people(ctx, ds, polygon)

        # Clean up temporary files for this video
        del ds
        _remove_temp_dir(ctx)

    logger.info("people extraction process completed successfully")
