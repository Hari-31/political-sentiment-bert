# Political Sentiment Classification with BERT

> Fine-tuning `bert-base-uncased` to classify 2012 U.S. election tweets (Obama/Romney) into **Negative / Neutral / Positive** — outperforming classical TF-IDF baselines by **+7 accuracy points**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E)
![Task](https://img.shields.io/badge/Task-3--class%20Sentiment-blue)
![Best Accuracy](https://img.shields.io/badge/Test%20Accuracy-67.6%25-success)

---

## TL;DR

Political tweets are hard: sarcasm, negation, abbreviations, and emotive language break bag-of-words models. I built a transfer-learning pipeline that fine-tunes BERT on ~11K labeled tweets and compares it head-to-head against tuned classical baselines. **BERT won decisively**, with its biggest gains on exactly the cases TF-IDF struggles with — contextual and sarcastic sentiment.

| Model | Accuracy | Weighted F1 | Notes |
|---|---|---|---|
| **BERT (`bert-base-uncased`)** | **67.6%** | **0.68** | Best overall; handles context & negation |
| VotingClassifier (LR + LinearSVC + NB) | ~60.8% | — | Strongest classical baseline |
| Linear SVC | ~59.0% | — | Weak on neutral class |

---

## Why this project

Three-way sentiment is meaningfully harder than binary because the **neutral** class sits ambiguously between weakly-positive and weakly-negative tweets. This project demonstrates:

- **Transfer learning in practice** — fine-tuning a pre-trained transformer with the Hugging Face `Trainer` API
- **A rigorous baseline-vs-transformer comparison** — quantifying *why* contextual models matter rather than assuming it
- **Task-aware preprocessing** — minimal cleaning for BERT (preserve context) vs. aggressive cleaning for TF-IDF (reduce noise)

---

## Results in detail

### BERT per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative (–1) | 0.72 | 0.76 | 0.74 | 972 |
| Neutral (0) | 0.62 | 0.60 | 0.61 | 732 |
| Positive (1) | 0.67 | 0.63 | 0.65 | 551 |
| **Weighted Avg** | **0.67** | **0.68** | **0.68** | **2255** |

### Training dynamics

| Epoch | Train Loss | Val Loss | Accuracy |
|---|---|---|---|
| 1 | 0.882 | 0.776 | 0.676 |
| 2 | 0.669 | 0.789 | 0.680 |
| 3 | 0.520 | 0.869 | 0.677 |

**Key finding:** best generalization came at **Epoch 1** — later epochs showed rising validation loss (mild overfitting) while accuracy stayed flat. A good reminder that more epochs ≠ better models.

---

## Pipeline

```mermaid
flowchart LR
    A[Obama + Romney<br/>tweets .xlsx] --> B[Load & clean<br/>validate -1/0/1 labels]
    B --> C{Preprocessing}
    C -->|Minimal: strip HTML,<br/>normalize URLs/mentions| D[BERT path]
    C -->|Aggressive: contractions,<br/>lowercase, TF-IDF n-grams| E[Classical path]
    D --> F[BertTokenizer<br/>max_len=128]
    F --> G[Fine-tune<br/>BertForSequenceClassification]
    E --> H[LinearSVC / NB /<br/>VotingClassifier]
    G --> I[Evaluate + Predict<br/>on unlabeled tweets]
    H --> I
```

### How the two preprocessing strategies differ

| Step | BERT (minimal) | Classical (aggressive) |
|---|---|---|
| HTML / URLs / mentions | Cleaned & standardized | Removed |
| Stopwords & punctuation | **Kept** (context matters) | Removed |
| Lowercasing | No | Yes |
| Features | Subword tokens (`max_len=128`) | TF-IDF, n-grams (1–3), 50K features |

---

## Tech stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `datasets` · `scikit-learn` · `pandas` · `NumPy`

**Model config:** `bert-base-uncased`, 3 labels · batch size 16 · LR 2e-5 · weight decay 0.01 · 3 epochs · GPU.

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<your-username>/political-sentiment-bert.git
cd political-sentiment-bert

# 2. Install
pip install torch transformers datasets scikit-learn pandas numpy openpyxl

# 3. Run (Jupyter / Colab — GPU recommended)
jupyter notebook Sentimental_Analysis.ipynb
```

The notebook expects `training-Obama-Romney-tweets.xlsx` (with `Obama` and `Romney` sheets). It trains BERT, evaluates on a stratified 20% test split, then generates predictions for the unlabeled test files and exports them to `.xlsx` / `.txt`.

---

## Repository structure

```
.
├── Sentimental_Analysis.ipynb     # End-to-end pipeline: load → clean → tokenize → fine-tune → predict
├── report.pdf                     # Full methodology, experiments, and analysis
└── README.md
```

---

## What I learned

- **Preprocessing must match the model.** Aggressive cleaning that helps TF-IDF actively *hurts* BERT — it strips the context the attention mechanism relies on.
- **Neutral is the hard class.** It consistently had the lowest F1 across all models; neutral tweets often look like weak positives/negatives. A multi-stage classifier or sharper label definitions could close this gap.
- **Watch validation curves, not just accuracy.** Epoch 1 generalized best; I'd use early stopping in a production setup.
- **Baselines earn their keep.** They quantified the exact size of the transformer's advantage instead of leaving it as an assumption.

---

## Possible extensions

- Swap in `roberta-base` / `bertweet` (pre-trained on tweets) for likely gains
- Add early stopping + class-weighted loss to lift the neutral class
- Calibrate confidence scores for downstream opinion-tracking use cases

---

## Authors

**Hari Krishna Reddy Padala** · **Tejaswi Velaga**
CS 583 Research Project

## References

Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL-HLT · Wolf et al. (2020), *Transformers: State-of-the-Art NLP*, EMNLP System Demonstrations.
