[English](README.md) · **Українська**

# Розпізнавання назв гір у тексті

Ettin 68M знаходить назви вершин і хребтів в англомовних реченнях та повертає їхні межі в тексті. За точним збігом меж модель отримала **89,60% F1** на 198 реченнях для відбору та **78,82%** на 180 наукових уривках. У другій вибірці вона додала 31 зайву згадку та пропустила 12. Імена людей і географічні означення досі спричиняють помилки.

[Пейпер](research/dose_v1/paper.md) · [Датасет](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition) · [Відтворення](research/final/README.md)

Усі 11 304 речення доступні [одним файлом JSONL](https://huggingface.co/datasets/LatkoNazar/mountain-name-recognition/resolve/main/data/mountain-ner.jsonl?download=true). Колонка `split` зберігає призначення рядка, а `epochs` визначає, у яких епохах він бере участь. Команда `python export_dataset.py out` відтворює файл і перевіряє контрольні суми чотирьох епох.

## Тренування

Встанови Python 3.12. Перший запуск завантажить базовий Ettin. Скрипт збере 10 000 речень із файлів репозиторію та підставить варіанти для 827 речень у першій і третій епохах. Ваги збережуться в `models/ettin-voice-17/`. Відео нижче показує попередню CRF.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-encoder.txt
python train_encoder.py --voice --seed 17
python mountain.py "We climbed Mount Everest and Mont Blanc."
```

## Попередня модель CRF та відео

[Notebook](notebooks/demo.ipynb) · [CRF](models/mountain.crfsuite)

[Завантажити MP4](https://raw.githubusercontent.com/LatkoNazar/mountain-name-recognition/master/demo/mountain-name-recognition.mp4?v=dark1) · 15 с · 1920 × 1080 · 30 кадрів/с · без звуку

https://github.com/user-attachments/assets/68978d39-560e-40e2-9f77-a069df444e53

### Що виміряли

У 396 тестових реченнях модель точно визначила обидві межі 115 зі 126 згадок і додала чотири зайві. Точність становить **96,64%**, повнота **91,27%**, F1 **93,88%**. Із 34 згадок, яких не було серед розмічених назв у навчальній частині, знайдено 26. Серед [помилок](results/errors.json) є пропущена назва Etna.

Корпус містить 449 згенерованих послідовностей і 1 584 записи з CSV. Після вилучення трьох дублікатів отримали 1 634 навчальні та 396 тестових речень. Однакові назви й подібні шаблони трапляються в обох частинах. Походження та ліцензію вихідного CSV не задокументовано.

### Локальний запуск

Використай Python 3.12. Модель CRF працює на CPU. Текст згадки відновлюється зрізом `text[start:end]`, права межа не входить до результату.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-encoder.txt
python train.py --augmented
python inference.py "We climbed Mount Everest and Mont Blanc."
python -m pytest -q
streamlit run app.py
```

Команда `python train.py` повторно навчає модель та оновлює [метрики](results/metrics.json). Після навчання виконай `python export_demo.py`, щоб оновити браузерні ваги. Попередні експерименти з BERT збережено окремо в [NER](NER/).
