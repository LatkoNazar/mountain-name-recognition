from NER.paths import TOKENIZED_DATASET_DIR


def _is_incompatible_saved_dataset_error(error: Exception) -> bool:
    message = str(error)
    return "Feature type 'List' not found" in message


def load_or_rebuild_tokenized_dataset():
    try:
        return load_from_disk(str(TOKENIZED_DATASET_DIR))
    except FileNotFoundError:
        print(
            f"Tokenized dataset not found at {TOKENIZED_DATASET_DIR}. Rebuilding it from source data..."
        )
    except ValueError as error:
        if not _is_incompatible_saved_dataset_error(error):
            raise
        print(
            "Saved tokenized dataset is incompatible with the installed 'datasets' version. "
            "Rebuilding it from source data..."
        )

    build_and_save_dataset()
    return load_from_disk(str(TOKENIZED_DATASET_DIR))


def load_from_disk(path):
    from datasets import load_from_disk as load

    return load(path)


def build_and_save_dataset():
    from src.data_preparation.build_dataset import build_and_save_dataset as build

    return build()
