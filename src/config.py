"""Shared paths and constants for the Agentic NEISS project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"
REF = ROOT / "reference"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
for p in (SPLITS, PROCESSED, REPORTS, LOGS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = [0, 2, 3, 4, 5]
CLASS_NAMES = {0: "Released", 2: "Hospitalized", 3: "Transferred", 4: "Observation", 5: "Fatality"}
DISPO_MAP = {1: 0, 4: 2, 2: 3, 5: 4, 8: 5}  # raw NEISS code -> model class (6 and 9 dropped)

FIELDS = [
    "Age", "Gender", "Hispanic", "Body_Part", "Diagnosis", "Body_Part_2", "Diagnosis_2",
    "Product_1", "Product_2", "Product_3", "Location", "Fire_Involvement", "Alcohol", "Drug",
]
ML_FEATURES = [
    "Age", "Gender", "Hispanic", "Body_Part", "Diagnosis", "Body_Part_2", "Diagnosis_2",
    "Location", "Fire_Involvement", "Alcohol", "Drug", "C_Product_1", "C_Product_2", "C_Product_3",
]

# Local LLM, served by Ollama.
LLM_MODEL = "qwen2.5:3b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
