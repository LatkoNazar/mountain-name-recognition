from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TOKENIZED_DATASET_DIR = PROCESSED_DATA_DIR / "my_tokenized_ner_dataset"

MODELS_DIR = PROJECT_ROOT / "models"
TRANSFORMERS_MODEL_DIR = MODELS_DIR / "mountain-ner-model"
TRANSFORMERS_BEST_MODEL_DIR = TRANSFORMERS_MODEL_DIR / "best-model"

TORCH_MODELS_MODEL_PATH = MODELS_DIR / "torch-trained_model.pth"
TORCH_MODEL_PATHS = (
    TORCH_MODELS_MODEL_PATH,
)
