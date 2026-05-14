# Документація до програмного коду NER-проєкту

**Проєкт:** Mountain Name Finder — розпізнавання назв гір (NER)  
**Мова програмування:** Python 3.10+  
**Основні бібліотеки:** PyTorch, Hugging Face Transformers, Datasets, seqeval

---

## Структура файлів

```
AI Курсова/
├── NER/
│   ├── train_transformers.py   # Навчання через Hugging Face Trainer
│   ├── train_torch.py          # Кастомний цикл навчання PyTorch
│   ├── inference.py            # Інференс (передбачення)
│   └── demo.py                 # Демонстрація результатів
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
└── results/
```

---

## Файл `notebooks/01_dataset_preparation.ipynb`

### Призначення
Збір, об'єднання та форматування даних для навчання. Результатом є токенізований датасет, збережений у директорії `data/processed/my_tokenized_ner_dataset/`.

### Ключові функції

**`convert_spans_to_bio(text, spans)`**
Перетворює позначки символьних позицій у формат BIO-нотації.
- **Вхід:** `text` — рядок тексту; `spans` — список `(start, end, label)`
- **Вихід:** список пар `(token, tag)` у форматі CoNLL

**Формат вихідних даних (CoNLL/BIO):**
```
The          O
Carpathian   B-MOUNTAIN
Mountains    I-MOUNTAIN
are          O
```
Кожен токен і його тег розміщені на одному рядку через пробіл. Речення розділяються порожнім рядком.

**Розбиття датасету:**
- Train: 70%
- Validation: 15%
- Test: 15%

---

## Файл `train_transformers.py`

### Призначення
Навчання NER-моделі через високорівневий API `Trainer` від Hugging Face.

### Глобальні змінні

| Змінна | Тип | Опис |
|---|---|---|
| `label_list` | `list[str]` | `["O", "B-MOUNTAIN", "I-MOUNTAIN"]` |
| `label_to_id` | `dict` | Відображення тег → числовий ID |
| `id_to_label` | `dict` | Відображення числовий ID → тег |
| `tokenizer` | `AutoTokenizer` | Токенізатор `bert-base-multilingual-cased` |
| `model` | `AutoModelForTokenClassification` | BERT з класифікаційним шаром |

### Функція `tokenize_and_align_labels_new(examples)`
Виконує токенізацію та вирівнювання міток для батчу прикладів.

**Алгоритм:**
1. Токенізує список слів з `is_split_into_words=True`
2. Для кожного токена через `word_ids()` визначає, до якого слова він належить
3. Першому субслову кожного слова призначається реальна мітка
4. Усім наступним субсловам — мітка `-100` (ігнорується при розрахунку loss)
5. Токенам `[CLS]` та `[SEP]` — мітка `-100`

### Функція `compute_metrics(p)`
Розраховує метрики якості після кожної епохи валідації.
- **Вхід:** `p` — `EvalPrediction(predictions, label_ids)`
- **Вихід:** словник `{precision, recall, f1, accuracy}`
- Використовує бібліотеку `seqeval` для стандартної оцінки NER

### Конфігурація навчання (`TrainingArguments`)

| Параметр | Значення |
|---|---|
| `learning_rate` | `2e-5` |
| `per_device_train_batch_size` | `16` |
| `num_train_epochs` | `3` |
| `weight_decay` | `0.01` |
| `eval_strategy` | `"epoch"` |
| `load_best_model_at_end` | `True` |

### Запуск
```bash
python NER/train_transformers.py
```
Модель зберігається у `./models/mountain-ner-model/best-model/` відносно кореня проєкту.

---

## Файл `train_torch.py`

### Призначення
Кастомний цикл навчання PyTorch для більшого контролю над процесом.

### Функція `train(model, epochs, learning_rate, device)`
Головна функція навчання.

**Параметри:**
- `model` — екземпляр `AutoModelForTokenClassification`
- `epochs` — кількість епох (за замовчуванням `5`)
- `learning_rate` — швидкість навчання (за замовчуванням `1e-5`)
- `device` — `"cuda"` або `"cpu"`

**Алгоритм навчання:**
```
TRAIN фаза (model.train()):
  для кожного батчу:
    1. optimizer.zero_grad()
    2. outputs = model(**batch)         # forward pass
    3. loss = outputs.loss
    4. loss.backward()                  # backpropagation
    5. optimizer.step()                 # оновлення ваг

VALIDATION фаза (model.eval()):
  для кожного батчу (без torch.grad):
    1. outputs = model(**batch)
    2. зберігаємо logits та labels

Метрики:
  1. np.argmax(logits, axis=2) → predicted labels
  2. маска (labels != -100) → фільтрація службових токенів
  3. calculate_metrics() → Precision, Recall, F1
  4. plot_confusion_matrices() → матриці плутанини

scheduler.step()  # зменшення learning rate
```

**Повертає:** `(train_loss_list, val_loss_list, trained_model)`

### Функція `calculate_metrics(true_labels, pred_logits, name)`
Обчислює ключові метрики класифікації.
- Використовує `sklearn.metrics`: `f1_score`, `precision_score`, `recall_score`, `accuracy_score`, `confusion_matrix`
- **Повертає:** `(pd.DataFrame з метриками, confusion_matrix)`

### Функція `plot_confusion_matrices(matrix_train, title_train, matrix_val, title_val)`
Будує матриці плутанини для train і validation наборів поруч.
- Відображає числові значення в кожній комірці
- Кольорова шкала Blues

### Конфігурація

| Параметр | Значення |
|---|---|
| `learning_rate` | `1e-5` |
| `batch_size` | `16` |
| `epochs` | `5` |
| `optimizer` | `AdamW`, `weight_decay=0.01` |
| `scheduler` | `ExponentialLR`, `gamma=0.8` |

### Запуск
```bash
python NER/train_torch.py
```
Навчена модель зберігається як `./models/torch-trained_model.pth` відносно кореня проєкту.

---

## Файл `inference.py`

### Призначення
Завантаження навченої моделі та виконання передбачень на нових текстах.

### Константи

| Константа | Значення |
|---|---|
| `MODEL_PATH` | `"./models/torch-trained_model.pth"` |
| `BASE_MODEL` | `"bert-base-multilingual-cased"` |
| `TOKENIZER_REGEX` | `r'\b\w+\b|[^\w\s]'` |

### Функція `recognize_named_entities(text)`

**Вхід:** `text: str` — рядок тексту довільною мовою

**Алгоритм:**
1. Розбиття тексту на токени регулярним виразом `TOKENIZER_REGEX`
2. Токенізація BERT (`is_split_into_words=True`, `return_tensors="pt"`)
3. `forward pass` через модель (`torch.no_grad()`)
4. `torch.argmax(outputs.logits, dim=2)` → індекс класу для кожного токена
5. Фільтрація через `word_ids()` — лише перший субтокен кожного слова
6. Конвертація індексів у теги через `model.config.id2label`

**Повертає:** `(words: list[str], labels: list[str])`

**Приклад використання:**
```python
from NER.inference import recognize_named_entities

words, labels = recognize_named_entities(
    "The Julian Alps in Slovenia are beautiful."
)
for word, label in zip(words, labels):
    print(f"{word:<15} -> {label}")
```

---

## Файл `demo.py`

### Призначення
Демонстрація роботи навченої моделі на тестових прикладах.

### Логіка роботи
Імпортує `recognize_named_entities` з `inference.py`, запускає її для набору тестових речень (англійська та українська мови), виводить результат у форматі таблиці.

### Запуск
```bash
python NER/demo.py
```

### Очікуваний вивід
```
Result for: The Julian Alps in Slovenia offer pristine lakes.
The             -> O
Julian          -> O
Alps            -> B-MOUNTAIN
in              -> O
Slovenia        -> O
...

Result for: Говерла та Петрос - це гори в Карпатах.
Говерла         -> B-MOUNTAIN
та              -> O
Петрос          -> B-MOUNTAIN
...
```

---

## Встановлення та запуск

### Вимоги до системи
- Python 3.10+
- CUDA-сумісна GPU (рекомендовано для навчання, не обов'язково для інференсу)

### Встановлення залежностей
```bash
pip install -r requirements.txt
```

### Порядок виконання

1. **Підготовка датасету** (якщо не збережено):
   Відкрити та виконати `notebooks/01_dataset_preparation.ipynb`

2. **Навчання моделі** (обрати один зі способів):
   ```bash
   python NER/train_torch.py           # PyTorch (рекомендовано)
   python NER/train_transformers.py    # Hugging Face Trainer
   ```

3. **Демонстрація результатів:**
   ```bash
   python NER/demo.py
   ```

### Примітки
- Для навчання потрібна директорія `./data/processed/my_tokenized_ner_dataset/` або попереднє виконання `notebooks/01_dataset_preparation.ipynb`
- Модель завантажується з `./models/torch-trained_model.pth` для інференсу
- Перше завантаження `bert-base-multilingual-cased` потребує підключення до інтернету (~700 МБ)
