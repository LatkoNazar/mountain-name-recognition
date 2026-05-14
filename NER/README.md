# Mountain Name Finder (NER Model)

This is a project I built to find mountain names in sentences. It's a Named Entity Recognition (NER) task for just one entity: MOUNTAIN.

## 1. Getting the Data

I didn't have a dataset, so I had to build one myself. I got data from two places:

-   AI-Generated Data: I used an AI to generate a bunch of sentences that had mountain names in them.
-   Converted Data: I also had a .csv file where mountain names were marked by their character positions (like "from character 4 to 24"). I wrote a Python script (`convert_spans_to_bio`) to change this into the word-by-word format I needed.

I mixed these two datasets together to get more data for training.

## 2. The "BIO" Notation

To teach the model, I had to tag every single word. I used the standard "BIO" system:

-   `B-MOUNTAIN`: This marks the Beginning of a mountain's name ("Mount").
-   `I-MOUNTAIN`: This marks a word Inside a mountain's name ("Everest").
-   `O`: This marks a word as Outside, or not a mountain ("we", "climbed", ".").

I saved this dataset in the CoNLL format. This is just a simple text file where each word and its tag are on a new line. I used a blank line to separate sentences.

Example (`train.txt`):

Mount B-MOUNTAIN
Everest I-MOUNTAIN
is O
tall O
. O

We O
climbed O
Говерлу B-MOUNTAIN
. O

## 3. The Tricky Part: Tokenization & Alignment

This was the hardest part. The BERT model I used doesn't see words like I do. It uses a "subword" tokenizer, which can split one word into multiple pieces.

-   I see: "Himalayas"
-   BERT sees: ["Hima", "##layas"]

This created a problem. If my dataset says "Himalayas" is `B-MOUNTAIN`, what tags do I give to "Hima" and "##layas"?

The Solution (Label Alignment):

I used the standard trick for this:

1.  Give the first subword the real tag (e.g., "Hima" gets `B-MOUNTAIN`).
2.  Give all other subwords from that same word a special label: `-100`.

The reason for `-100` is that the PyTorch loss function (CrossEntropyLoss) knows to completely ignore any token with this label. This way, the model is only trained to predict the tag for the first subword. I handled all of this in my `tokenize_and_align_labels_new` function.

## 4. Training the Model

I used the Hugging Face `transformers` library to make this easier.

-   Model: I used `bert-base-multilingual-cased`. It's a model that already knows many languages (including English and Ukrainian), which was perfect for my data. I loaded it with `AutoModelForTokenClassification`. This class already has the BERT base plus a NER "head" (a classifier layer) on top, so it's ready for training.

-   The `Trainer`: I used the `Trainer` class, which handles the whole training and validation loop. I just had to give it:
    1.  `tokenized_datasets`: My data, after I processed it with the tokenizer.
    2.  `TrainingArguments`: A class to set the learning rate (2e-5), batch size (16), and number of epochs (3).
    3.  `DataCollatorForTokenClassification`: A helper that pads my sentences. It makes sure all sentences in a batch are the same length by adding `[PAD]` tokens.
    4.  `compute_metrics`: A function I wrote that uses the `seqeval` library to calculate Precision, Recall, and F1-score.

Also I created pytorch classic training cycle to be able to customize it.

-   Custom Training Loop: I wrote a manual `train_and_evaluate` function. This loop handles everything:
    1.  Moving data batches to the GPU.
    2.  Getting the `loss` and `logits` directly from the model.
    3.  Calculating `loss.backward()` and `optimizer.step()`.
    4.  Running a `model.eval()` loop with `torch.no_grad()`.
    5.  Collecting all predictions and labels, filtering out the `-100` tokens, and using the `seqeval` library to calculate detailed metrics.
    6.  Printing a custom, formatted table of metrics at the end of each epoch.

## 5. The Results! (Table for Classic pytorch training cycle)

The model trained for 3 epochs and the results were great. The final F1-score of 96% means the model is very accurate.

| Epoch | Training Loss | Validation Loss | Precision | Recall   | F1       | Accuracy |
| ----- | ------------- | --------------- | --------- | -------- | -------- | -------- |
| 1     | 0.1287        | 0.0331          | 0.992113  | 0.991737 | 0.991889 | 0.991737 |
| 2     | 0.0207        | 0.0120          | 0.996643  | 0.996557 | 0.996585 | 0.996557 |
| 3     | 0.0087        | 0.0130          | 0.996369  | 0.996098 | 0.996168 | 0.996098 |
| 4     | 0.0055        | 0.0100          | 0.997555  | 0.997475 | 0.997499 | 0.997475 |
| 5     | 0.0033        | 0.0117          | 0.997570  | 0.997475 | 0.997501 | 0.997475 |

![Results](../results/training_results.png)

## How to Use the Final Model (Prediction)

You can use the final, trained model from the project root:

```python
from NER.inference import recognize_named_entities

texts = [
    "The Julian Alps in Slovenia offer pristine lakes and picturesque landscapes.",
    "Говерла та Петрос - це гори в Карпатах."
]

for text in texts:
    print(f"Result for: {text}")
    words, labels = recognize_named_entities(text)
    for pair in zip(words, labels):
        print(f"{pair[0]:<15} -> {pair[1]}")
    print()
```
