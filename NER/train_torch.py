if __package__ in {None, ""}:
    from script_bootstrap import ensure_project_root_on_path
else:
    from NER.script_bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification

from NER.dataset_loader import load_or_rebuild_tokenized_dataset
from NER.paths import MODELS_DIR, TOKENIZED_DATASET_DIR, TORCH_MODEL_PATHS

label_list = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased", chat_template=None)
label_to_id = {label: i for i, label in enumerate(label_list)}
id_to_label = {i: label for i, label in enumerate(label_list)}
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)


def tokenize_and_align_labels_new(examples):
    tokenized_inputs = tokenizer(
        examples["words"],
        truncation=True,
        is_split_into_words=True,
    )

    labels = []
    for i, tags in enumerate(examples["tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                try:
                    label_ids.append(label_to_id[tags[word_idx]])
                except KeyError:
                    print(f"Error: Unknown tag '{tags[word_idx]}' in sentence {i}")
                    label_ids.append(-100)
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


def build_dataloaders():
    tokenized_datasets = load_or_rebuild_tokenized_dataset()
    tokenized_datasets = tokenized_datasets.map(tokenize_and_align_labels_new, batched=True)
    tokenized_datasets = tokenized_datasets.remove_columns(["words", "tags", "__index_level_0__"])

    train_loader = DataLoader(
        tokenized_datasets["train"],
        shuffle=True,
        batch_size=16,
        collate_fn=data_collator,
    )
    val_loader = DataLoader(
        tokenized_datasets["val"],
        shuffle=False,
        batch_size=16,
        collate_fn=data_collator,
    )
    test_loader = DataLoader(
        tokenized_datasets["test"],
        shuffle=False,
        batch_size=16,
        collate_fn=data_collator,
    )

    return train_loader, val_loader, test_loader


def build_model():
    return AutoModelForTokenClassification.from_pretrained(
        "bert-base-multilingual-cased",
        num_labels=len(label_list),
        id2label=id_to_label,
        label2id=label_to_id,
    )


def calculate_metrics(true_labels, pred_logits, dataset_part_name):
    f1 = f1_score(true_labels, pred_logits, average="weighted")
    precision_metric = precision_score(true_labels, pred_logits, average="weighted", zero_division=0)
    recall_metric = recall_score(true_labels, pred_logits, average="weighted", zero_division=0)
    accuracy = accuracy_score(true_labels, pred_logits)
    labels_for_cm = [label_to_id[label] for label in label_list]
    confusion_matrix_ = confusion_matrix(true_labels, pred_logits, labels=labels_for_cm)

    return pd.DataFrame(
        {dataset_part_name: [f1, precision_metric, recall_metric, accuracy]},
        index=["f1_score", "precision", "recall", "accuracy"],
    ), confusion_matrix_


def plot_confusion_matrices(matrix_train, title_train, matrix_val, title_val):
    labels = label_list
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, matrix, title in zip(axes, [matrix_train, matrix_val], [title_train, title_val]):
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=np.max([matrix_val[1:, 1:]]))
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.set_title(title, fontsize=11)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=9)

    plt.tight_layout()
    plt.show()


def train(model, train_loader, val_loader, epochs=5, learning_rate=0.0001, device="cuda"):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model = model.to(device)

    print("DEVICE: ", device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = ExponentialLR(optimizer, gamma=0.8)

    train_loss_list = []
    val_loss_list = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        list_train_logits = []
        list_train_labels = []

        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            list_train_logits.append(outputs.logits.detach().cpu().numpy())
            list_train_labels.append(batch["labels"].detach().cpu().numpy())

        model.eval()
        val_loss = 0.0
        list_val_logits = []
        list_val_labels = []

        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}

                outputs = model(**batch)
                loss = outputs.loss
                val_loss += loss.item()

                list_val_logits.append(outputs.logits.detach().cpu().numpy())
                list_val_labels.append(batch["labels"].detach().cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        avg_train_loss = train_loss / len(train_loader)
        scheduler.step()

        active_train_labels_list = []
        active_train_preds_list = []
        for labels_batch, logits_batch in zip(list_train_labels, list_train_logits):
            preds_batch = np.argmax(logits_batch, axis=2)
            mask = labels_batch != -100
            active_train_labels_list.append(labels_batch[mask])
            active_train_preds_list.append(preds_batch[mask])
        final_train_labels = np.concatenate(active_train_labels_list)
        final_train_preds = np.concatenate(active_train_preds_list)

        active_val_labels_list = []
        active_val_preds_list = []
        for labels_batch, logits_batch in zip(list_val_labels, list_val_logits):
            preds_batch = np.argmax(logits_batch, axis=2)
            mask = labels_batch != -100
            active_val_labels_list.append(labels_batch[mask])
            active_val_preds_list.append(preds_batch[mask])

        final_val_labels = np.concatenate(active_val_labels_list)
        final_val_preds = np.concatenate(active_val_preds_list)

        train_metrics, train_conf_m = calculate_metrics(final_train_labels, final_train_preds, "train")
        val_metrics, val_conf_m = calculate_metrics(final_val_labels, final_val_preds, "validation")

        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        print(pd.concat([train_metrics, val_metrics], axis=1))

        plot_confusion_matrices(
            train_conf_m,
            f"Train CM (Epoch {epoch + 1})",
            val_conf_m,
            f"Validation CM (Epoch {epoch + 1})",
        )

        train_loss_list.append(avg_train_loss)
        val_loss_list.append(avg_val_loss)

    return train_loss_list, val_loss_list, model


def save_model(model):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for model_path in TORCH_MODEL_PATHS:
        torch.save(model, str(model_path))
    print(f"Model saved to {TORCH_MODEL_PATHS[0]}")


def main():
    train_loader, val_loader, _test_loader = build_dataloaders()
    model_to_train = build_model()
    _train_loss, _val_loss, trained_model = train(
        model_to_train,
        train_loader,
        val_loader,
        epochs=5,
        learning_rate=0.00001,
        device="cuda",
    )
    save_model(trained_model)


if __name__ == "__main__":
    main()
