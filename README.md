# DistilBERT Fine-Tuned on IMDB for Masked Language Modeling

A Transformer-based Masked Language Model built by fine-tuning `distilbert-base-uncased` on the IMDB movie reviews dataset.

The model learns domain-specific vocabulary, writing styles, and contextual patterns from movie reviews to predict masked tokens in text.

## Model

- **Architecture:** DistilBERT
- **Base Model:** `distilbert-base-uncased`
- **Task:** Masked Language Modeling (MLM)
- **Dataset:** Stanford NLP IMDB
- **Training Samples:** 10,000
- **Validation Samples:** 1,000
- **Training Epochs:** 3
- **Learning Rate:** 2e-5
- **Maximum Sequence Length:** 128 tokens

## Training Results

The model demonstrates a significant performance improvement in language understanding on movie reviews over the baseline pre-trained checkpoint:

| Phase | Loss | Perplexity |
| :--- | :---: | :---: |
| **Baseline (Pre-trained)** | ~3.09 | **21.94** |
| **After 3 Epochs Fine-Tuning** | **2.49** | **12.05** |

*These results are from the current evaluation experiment. Performance should be interpreted in the context of the evaluation dataset and masking procedure.*

## Training Details

The model was fine-tuned using Hugging Face Transformers.

The training process included:

1. Loading and preprocessing the IMDB dataset.
2. Tokenizing movie reviews using the DistilBERT tokenizer.
3. Grouping tokenized text into sequences of 128 tokens.
4. Applying dynamic masking for Masked Language Modeling.
5. Fine-tuning the pretrained DistilBERT model.
6. Evaluating masked-token prediction performance.

## Example Usage

Install the required libraries:

```bash
pip install transformers torch
```

Load the model:

```python
from transformers import pipeline

mask_filler = pipeline(
    "fill-mask",
    model="Gharby/distilbert-base-uncased-finetuned-imdb"
)

results = mask_filler(
    "This movie was absolutely [MASK]!"
)

for result in results:
    print(
        result["token_str"],
        result["score"]
    )
```

## Repository Structure

```text
distilbert-imdb-masked-language-model/
│
├── notebooks/
│   └── distilbert_imdb_mlm.ipynb
│
├── results/
│   ├── training_loss.png
│   └── prediction_examples.png
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Model Availability

The trained model and its detailed model card are hosted on Hugging Face:

**[Gharby/distilbert-base-uncased-finetuned-imdb](https://huggingface.co/Gharby/distilbert-base-uncased-finetuned-imdb)**

## Future Improvements

Potential improvements include expanding the training dataset, optimizing hyperparameters, experimenting with masking strategies, and evaluating generalization across different text domains.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Google Colab
- DistilBERT

## Author

**Abdulrahman Mostafa**

Computer Science and Artificial Intelligence Graduate — Cairo University

[Hugging Face Profile](https://huggingface.co/Gharby)
