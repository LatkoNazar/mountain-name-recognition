# Mountain NER — Курсова робота з Штучного Інтелекту

**Тема:** Розпізнавання іменованих сутностей (Named Entity Recognition) для ідентифікації назв гірських масивів у багатомовних текстах

---

## Структура проєкту

```
AI Курсова/
├── NER/
│   ├── paths.py                      # Єдині шляхи для запуску з кореня
│   ├── train_transformers.py         # Навчання через Hugging Face Trainer
│   ├── train_torch.py                # Кастомний цикл навчання PyTorch
│   ├── inference.py                  # Модуль інференсу
│   └── demo.py                       # Демонстрація результатів
├── data/
│   ├── raw/                          # Сирі дані
│   └── processed/                    # Підготовлені та токенізовані дані
├── models/                           # Навчені моделі
├── notebooks/                        # Дослідницькі ноутбуки
├── results/                          # Графіки й результати
├── docs/
│   ├── Coursework_Report.md          # Пояснювальна записка (повний звіт)
│   └── Code_Documentation.md        # Документація до коду (Етапи 3-4)
└── requirements.txt                  # Залежності
```

---

## Швидкий старт

### 1. Встановлення залежностей

```bash
pip install -r requirements.txt
```

### 2. Завантаження моделей (Google Drive)

Завантажте навчені моделі та помістіть їх у відповідні директорії в корені проєкту:

- `torch-trained_model.pth` → `./models/torch-trained_model.pth`
- `mountain-ner-model/` → `./models/mountain-ner-model/`

Посилання: https://drive.google.com/drive/u/0/folders/1zLWbKW97W_wIoXB-VpXZopmR7_xRjmHe

### 3. Запуск демонстрації

```bash
python NER/demo.py
```

### 4. Навчання моделі (опціонально)

```bash
# Варіант 1 — кастомний PyTorch (5 епох, зберігає .pth)
python NER/train_torch.py

# Варіант 2 — Hugging Face Trainer (3 епохи, зберігає HF-формат)
python NER/train_transformers.py
```

---

## Результати

| Метрика | Значення |
|---|---|
| F1-score | **99.75%** |
| Precision | 99.75% |
| Recall | 99.74% |
| Accuracy | 99.74% |

---

## Документація

- **Пояснювальна записка:** [`docs/Coursework_Report.md`](./docs/Coursework_Report.md)
- **Документація коду:** [`docs/Code_Documentation.md`](./docs/Code_Documentation.md)
- **NER README:** [`NER/README.md`](./NER/README.md)
