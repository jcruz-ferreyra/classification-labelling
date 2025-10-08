# select_initial_batch/__init__.py
from .people_extraction import extract_people
from .types import PeopleExtractionContext

__all__ = [
    # coco_fetching
    "extract_people",
    # types
    "PeopleExtractionContext",
]
