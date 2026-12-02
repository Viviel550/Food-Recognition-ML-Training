"""Stałe i ścieżki projektu."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
IMAGES_DIR = ARTIFACTS / "images"
RESULTS_DIR = ARTIFACTS / "results"
METADATA_PATH = ARTIFACTS / "metadata.parquet"
MODEL_PATH = ARTIFACTS / "food_recognizer.joblib"

HF_DATASET = "Humanbased-AI/MM-Food-100K"
IMG_SIZE = 128  # rozmiar obrazów wejściowych sieci (piksele)
SEED = 42


def ensure_dirs() -> None:
    for d in (ARTIFACTS, IMAGES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
