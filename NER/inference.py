import re
from functools import lru_cache

if __package__ in {None, ""}:
    from script_bootstrap import ensure_project_root_on_path
else:
    from NER.script_bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from NER.paths import TORCH_MODEL_PATHS, TRANSFORMERS_BEST_MODEL_DIR

label_list = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
id_to_label = {i: label for i, label in enumerate(label_list)}
label_to_id = {label: i for i, label in enumerate(label_list)}
BASE_MODEL = "bert-base-multilingual-cased"
TOKENIZER_REGEX = re.compile(r'\b\w+\b|[^\w\s]')


@lru_cache(maxsize=1)
def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    for path in TORCH_MODEL_PATHS:
        if path.exists():
            print(f"Loading PyTorch model from {path}...")
            model = torch.load(path, map_location=torch.device("cpu"), weights_only=False)
            model.eval()
            print("Model loaded.")
            return tokenizer, model

    if TRANSFORMERS_BEST_MODEL_DIR.is_dir():
        print(f"Loading Hugging Face model from {TRANSFORMERS_BEST_MODEL_DIR}...")
        model = AutoModelForTokenClassification.from_pretrained(str(TRANSFORMERS_BEST_MODEL_DIR))
        tokenizer = AutoTokenizer.from_pretrained(str(TRANSFORMERS_BEST_MODEL_DIR))
        model.eval()
        print("Model loaded.")
        return tokenizer, model

    expected_paths = [str(path) for path in TORCH_MODEL_PATHS]
    expected_paths.append(str(TRANSFORMERS_BEST_MODEL_DIR))
    raise FileNotFoundError(
        "No trained model found. Expected one of: " + ", ".join(expected_paths)
    )


def recognize_named_entities(text):
    tokenizer, model = load_model_and_tokenizer()
    text_split = TOKENIZER_REGEX.findall(text)

    tokenized_input = tokenizer(
        text_split,
        truncation=True,
        is_split_into_words=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**tokenized_input)

    predictions = torch.argmax(outputs.logits, dim=2)
    word_ids = tokenized_input.word_ids(batch_index=0)

    current_word = -1

    words = []
    pred_labels = []
    for i, pred_index in enumerate(predictions[0]):
        pred_label = model.config.id2label[pred_index.item()]

        word_idx = word_ids[i]
        if word_idx is None:
            continue

        if word_idx != current_word:
            current_word = word_idx
            original_word = text_split[word_idx]

            words.append(original_word)
            pred_labels.append(pred_label)
    return words, pred_labels
