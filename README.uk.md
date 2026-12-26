[English](README.md) · **Українська**

# Розпізнавання назв гір за допомогою Ettin 68M

[Відеодемо та результати оцінювання](https://latkonazar.github.io/mountain-name-recognition/)

Модель розпізнавання іменованих сутностей (NER) знаходить в англійському тексті назви вершин і гірських хребтів. Для кожної згадки модель повертає оригінальне написання й позиції символів. Повторні згадки зберігаються окремо.

[Стаття](PAPER.md) · [Датасет](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition) · [Завантажити MP4](assets/ettin-68m.mp4) · 18 секунд · 1080p · без звуку

https://github.com/user-attachments/assets/1a7988fb-9a43-4197-9f11-a1d23fa61a41

Відео показує прогноз вибраної моделі. Курсор рухається по словах для зручності читання, а модель отримує весь уривок одразу. Золотий колір позначає початок назви, бірюзовий — продовження, сірий — решту токенів.

## Запуск без навчання

Завантажте [готову модель Ettin 68M](https://huggingface.co/LatkoNazar/mountain-ner-ettin-68m) з Hugging Face. Виконайте команди з кореня репозиторію у середовищі Python 3.12.

```bash
python -m pip install -r requirements.txt "huggingface_hub>=0.34,<1"
hf download LatkoNazar/mountain-ner-ettin-68m --local-dir models/hf-ettin
python inference.py --model models/hf-ettin "We climbed Mont Blanc and Mount Everest."
```

## Навчання й запуск

Потрібен Python 3.12. Корпус є в репозиторії. Скрипт завантажує зафіксовану версію [базового енкодера](https://huggingface.co/jhu-clsp/ettin-encoder-68m) і зберігає донавчену модель в `models/ettin-voice-17/`. Після навчання модель працює офлайн.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python inference.py "We climbed Mont Blanc and Mount Everest."
```

Перша згадка — `Mont Blanc` у межах `[11, 21)`. Зріз `text[start:end]` відновлює назву. Для обробки файлу подай по одному реченню в рядку командою `python inference.py < sentences.txt > mentions.jsonl`.

## Точний збіг меж назви

| Вибірка | Правильні | Зайві | Пропущені | F1 |
|---|---:|---:|---:|---:|
| Добір моделі · 198 речень | 56 | 3 | 10 | 89,60% |
| Наукові уривки · 180 речень | 80 | 31 | 12 | 78,82% |

За першою вибіркою обрали запуск із seed 17. Наукові уривки вже переглядали під час дослідження, а їхню розмітку незалежно не перевіряли. Іноді модель сприймає імена людей за назви гір. [Порівняння з CRF](PAPER.md#appendix-b-linear-chain-crf-comparison)

[Один файл JSONL](data/mountain-ner.jsonl) містить 11 304 записи. Кожна епоха охоплює 10 000 прикладів. У першій і третій епохах варіанти замінюють 827 оригіналів. Скрипт звіряє порядок і мітки з контрольними сумами початкового запуску. Умови використання джерел різняться, права на початковий CSV не задокументовано. Перед повторним використанням переглянь [опис даних](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition#sources-and-terms).

## Перевірка

```bash
python -m pip install pytest
python -m pytest -q
python -m experiments.evaluate
python -m experiments.evaluate --crf --verify
```

Остання команда тренує базову CRF для порівняння у статті. Щоб відтворити відео на Linux, встанови Pillow, FFmpeg із libx264, шрифти URW Base 35 та Liberation і виконай `python -m experiments.render`.
