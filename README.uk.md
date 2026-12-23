[English](README.md) · **Українська**

# Розпізнавання назв гір у тексті

Модель знаходить вершини й гірські хребти в англомовних реченнях. Для кожної згадки повертає назву та індекси символів.

[Підготовка даних](notebooks/dataset.ipynb) · [Приклад прогнозу](notebooks/demo.ipynb) · [Ваги](models/mountain.crfsuite) · [Звіт PDF](docs/report.pdf)

[Завантажити MP4](https://raw.githubusercontent.com/LatkoNazar/mountain-name-recognition/master/demo/mountain-name-recognition.mp4?v=dark1) · 15 с · 1920 × 1080 · 30 кадрів/с · без звуку

https://github.com/user-attachments/assets/68978d39-560e-40e2-9f77-a069df444e53

## Що виміряли

У 396 тестових реченнях модель точно визначила обидві межі 115 зі 126 згадок і додала чотири зайві. Точність становить **96,64%**, повнота **91,27%**, F1 **93,88%**. Із 34 згадок, яких не було серед розмічених назв у навчальній частині, знайдено 26. Серед [помилок](results/errors.json) є пропущена назва Etna.

Корпус містить 449 згенерованих послідовностей і 1 584 записи з CSV. Після вилучення трьох дублікатів отримали 1 634 навчальні та 396 тестових речень. Однакові назви й подібні шаблони трапляються в обох частинах. Походження та ліцензію вихідного CSV не задокументовано.

## Локальний запуск

Використай Python 3.12. Модель CRF працює на CPU. Текст згадки відновлюється зрізом `text[start:end]`, права межа не входить до результату.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py "We climbed Mount Everest and Mont Blanc."
python -m pytest -q
streamlit run app.py
```

Команда `python train.py` повторно навчає модель та оновлює [метрики](results/metrics.json). Після навчання виконай `python export_demo.py`, щоб оновити браузерні ваги. Попередні експерименти з BERT збережено окремо в [NER](NER/).
