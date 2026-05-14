"""
convert_spans_to_bio.py — Конвертація span-розмітки у BIO-формат

Модуль відповідає за перетворення датасету з позиційною розміткою
(character-level spans) у послівну BIO-розмітку, яка є стандартом
для задач Named Entity Recognition.

Вхід:  CSV-файл з колонками 'text' та 'marker' (список span-пар)
Вихід: CoNLL-файл у форматі "слово тег" (один рядок на токен)

Автор: Назар Латко
"""

import re
import ast
import pandas as pd


TOKENIZER_REGEX = re.compile(r'\b\w+\b|[^\w\s]')


def convert_spans_to_bio_from_csv(input_csv_path: str) -> list[dict]:
    """
    Конвертує CSV з позиційною розміткою гір у BIO-формат.

    Алгоритм:
        1. Зчитує CSV з колонками 'text' (речення) та 'marker' (список span-пар).
        2. Токенізує кожне речення регулярним виразом (слова + пунктуація).
        3. Для кожного span визначає, які токени потрапляють у діапазон.
        4. Перший токен у span отримує тег B-MOUNTAIN, решта — I-MOUNTAIN.
        5. Усі інші токени отримують тег O.

    Args:
        input_csv_path: Шлях до CSV-файлу з вхідними даними.

    Returns:
        Список словників виду {'words': [...], 'tags': [...]},
        де кожен словник відповідає одному реченню.
    """
    processed_sentences = []

    df = pd.read_csv(input_csv_path, usecols=['text', 'marker'])

    for index, row in df.iterrows():
        sentence = str(row['text'])
        spans_str = str(row['marker'])

        try:
            spans = ast.literal_eval(spans_str)
        except (ValueError, SyntaxError):
            print(f"Помилка парсингу span в рядку {index}, пропускаємо: {spans_str}")
            continue

        # Токенізація речення з визначенням позицій кожного слова
        words = []
        word_spans = []  # [(start_idx, end_idx), ...]
        for match in TOKENIZER_REGEX.finditer(sentence):
            words.append(match.group(0))
            word_spans.append(match.span())

        # Ініціалізація тегів
        tags = ['O'] * len(words)

        # Присвоєння BIO-тегів
        for span_start, span_end in spans:
            is_b_tag_set = False

            for i, (word_start, word_end) in enumerate(word_spans):
                if word_start >= span_start and word_end <= span_end:
                    if not is_b_tag_set:
                        tags[i] = 'B-MOUNTAIN'
                        is_b_tag_set = True
                    else:
                        tags[i] = 'I-MOUNTAIN'

        processed_sentences.append({"words": words, "tags": tags})

    return processed_sentences


def save_to_conll(sentences: list[dict], output_path: str) -> None:
    """
    Зберігає список речень у CoNLL-форматі.

    Формат CoNLL:
        Кожне слово і його тег записуються на окремому рядку,
        розділені пробілом. Речення відокремлюються порожнім рядком.

    Args:
        sentences: Список словників {'words': [...], 'tags': [...]}.
        output_path: Шлях до вихідного файлу.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for sentence_data in sentences:
            for word, tag in zip(sentence_data['words'], sentence_data['tags']):
                f.write(f"{word} {tag}\n")
            f.write("\n")

    print(f"Збережено {len(sentences)} речень у {output_path}")


if __name__ == "__main__":
    import os

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    csv_path = os.path.join(base_dir, "data", "raw", "mountain_dataset_with_markup.csv")
    output_path = os.path.join(base_dir, "data", "processed", "converted_train.txt")

    converted = convert_spans_to_bio_from_csv(csv_path)
    print(f"Приклад: {converted[0]}")
    save_to_conll(converted, output_path)
