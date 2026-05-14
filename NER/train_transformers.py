if __package__ in {None, ""}:
    from script_bootstrap import ensure_project_root_on_path
else:
    from NER.script_bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)
import evaluate

from NER.dataset_loader import load_or_rebuild_tokenized_dataset
from NER.paths import TOKENIZED_DATASET_DIR, TRANSFORMERS_BEST_MODEL_DIR, TRANSFORMERS_MODEL_DIR

LABEL_LIST = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
BASE_MODEL = "bert-base-multilingual-cased"

seqeval = evaluate.load("seqeval")


def compute_metrics(prediction_output):
    predictions, labels = prediction_output
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [LABEL_LIST[pred] for pred, label in zip(prediction, row_labels) if label != -100]
        for prediction, row_labels in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[label] for pred, label in zip(prediction, row_labels) if label != -100]
        for prediction, row_labels in zip(predictions, labels)
    ]

    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    tokenized_datasets = load_or_rebuild_tokenized_dataset()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABEL_LIST),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    training_args = TrainingArguments(
        output_dir=str(TRANSFORMERS_MODEL_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_strategy="epoch",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        push_to_hub=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["val"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Start...")
    trainer.train()

    TRANSFORMERS_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(TRANSFORMERS_BEST_MODEL_DIR))
    tokenizer.save_pretrained(str(TRANSFORMERS_BEST_MODEL_DIR))

    print(f"Training complete! Model saved to {TRANSFORMERS_BEST_MODEL_DIR}")


if __name__ == "__main__":
    main()
