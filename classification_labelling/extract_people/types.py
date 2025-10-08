from dataclasses import dataclass
from pathlib import Path


@dataclass
class PeopleExtractionContext:
    det_data_dir: Path
    cls_data_dir: Path

    dataset_folder: str
    output_folder: str

    polygons_json_path: Path

    motorcycle_iou_threshold: float

    minimum_side: int = 50

    det_padding: int = 5

    def __post_init__(self):
        if not self.det_dataset_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {self.det_dataset_dir}")

        if not self.polygons_json_path.exists():
            raise FileNotFoundError(f"Json file does not exist at: {self.polygons_json_path}")

    @property
    def det_dataset_dir(self) -> Path:
        return self.det_data_dir / self.dataset_folder

    @property
    def cls_output_dir(self) -> Path:
        return self.cls_data_dir / self.output_folder
