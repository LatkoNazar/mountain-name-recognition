"""
build_dataset.py — Побудова та токенізація NER-датасету

Модуль реалізує повний pipeline підготовки даних:
    1. Зчитування CoNLL-файлів (generated + converted)
    2. Об'єднання датасетів
    3. Розбиття на train/val/test (70/15/15)
    4. Токенізація через BERT tokenizer з вирівнюванням міток
    5. Збереження готового датасету на диск

Автор: Назар Латко
"""

import os
import re
import ast

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer

# ─── Константи ───────────────────────────────────────────────
LABEL_LIST = ["O", "B-MOUNTAIN", "I-MOUNTAIN"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

BASE_MODEL = "bert-base-multilingual-cased"

# Шляхи відносно кореня проекту
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
TOKENIZED_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, "my_tokenized_ner_dataset")


def read_conll_file(file_path: str) -> list[dict]:
    """
    Зчитує файл у форматі CoNLL і повертає список речень.

    Формат CoNLL передбачає:
        - Кожне слово та його тег на окремому рядку, розділені пробілом
        - Порожній рядок як роздільник між реченнями

    Args:
        file_path: Шлях до CoNLL-файлу.

    Returns:
        Список словників {'words': ['Mount', 'Everest', ...],
                          'tags':  ['B-MOUNTAIN', 'I-MOUNTAIN', ...]}.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    sentences = []
    current_words = []
    current_tags = []

    for line in content.split('\n'):
        line = line.strip()

        if not line:
            if current_words:
                sentences.append({"words": current_words, "tags": current_tags})
                current_words = []
                current_tags = []
        else:
            try:
                word, tag = line.split(maxsplit=1)
                current_words.append(word)
                current_tags.append(tag)
            except ValueError:
                print(f"Пропускаємо рядок з помилкою: '{line}'")

    if current_words:
        sentences.append({"words": current_words, "tags": current_tags})

    return sentences


def split_dataset(df: pd.DataFrame, test_val_size: float = 0.3):
    """
    Розбиває DataFrame на train/val/test вибірки.

    Співвідношення: train = 70%, val = 15%, test = 15%

    Args:
        df: Вхідний DataFrame з даними.
        test_val_size: Частка даних для val+test (за замовчуванням 0.3).

    Returns:
        Кортеж (train_df, val_df, test_df).
    """
    train, test_val = train_test_split(df, test_size=test_val_size, random_state=42)
    val, test = train_test_split(test_val, test_size=0.5, random_state=42)
    return train, val, test


def tokenize_and_align_labels(examples, tokenizer):
    """
    Токенізує речення та вирівнює мітки відповідно до subword-токенів.

    Проблема: BERT-токенізатор розбиває слова на subword-токени
    (наприклад, "Himalayas" → ["Hima", "##layas"]).
    Необхідно коректно присвоїти мітки кожному subword-токену.

    Стратегія вирівнювання:
        - Перший subword-токен отримує справжню мітку слова
        - Всі наступні subword-токени отримують мітку -100
        - Спеціальні токени [CLS], [SEP] отримують мітку -100
        - Мітка -100 ігнорується функцією втрат CrossEntropyLoss

    Args:
        examples: Batch з полями 'words' та 'tags'.
        tokenizer: Hugging Face токенізатор.

    Returns:
        Токенізований batch з доданим полем 'labels'.
    """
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
            if word_idx is None:  # [CLS], [SEP]
                label_ids.append(-100)
            elif word_idx != previous_word_idx:  # Перший subword-токен
                try:
                    label_ids.append(LABEL_TO_ID[tags[word_idx]])
                except KeyError:
                    print(f"Помилка: невідомий тег '{tags[word_idx]}' у реченні {i}")
                    label_ids.append(-100)
            else:  # Наступні subword-токени того ж слова
                label_ids.append(-100)
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


def build_and_save_dataset():
    """
    Повний pipeline побудови датасету:
        1. Зчитування CoNLL-файлів
        2. Об'єднання
        3. Розбиття train/val/test
        4. Токенізація з вирівнюванням міток
        5. Збереження на диск
    """
    # 1. Зчитування даних
    generated_path = os.path.join(RAW_DATA_DIR, "generated.txt")
    converted_path = os.path.join(PROCESSED_DATA_DIR, "converted_train.txt")

    generated_data = read_conll_file(generated_path)
    converted_data = read_conll_file(converted_path)

    print(f"Зчитано {len(generated_data)} речень з generated.txt")
    print(f"Зчитано {len(converted_data)} речень з converted_train.txt")

    # 2. Об'єднання
    train_df = pd.DataFrame(generated_data)
    converted_df = pd.DataFrame(converted_data)
    df = pd.concat([train_df, converted_df], axis=0)
    print(f"Загальний розмір датасету: {len(df)} речень")

    # 3. Розбиття
    train_df, val_df, test_df = split_dataset(df, 0.3)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 4. Токенізація
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, chat_template=None)

    datasets = DatasetDict({
        "train": Dataset.from_pandas(train_df),
        "val": Dataset.from_pandas(val_df),
        "test": Dataset.from_pandas(test_df),
    })

    tokenized_datasets = datasets.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer),
        batched=True
    )

    # 5. Збереження
    tokenized_datasets.save_to_disk(TOKENIZED_DATASET_PATH)
    print(f"Токенізований датасет збережено у {TOKENIZED_DATASET_PATH}")


if __name__ == "__main__":
    build_and_save_dataset()
