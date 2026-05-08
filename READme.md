Sentiment Analysis with BERT + Explainability


---

## Overview

This project fine-tunes **BERT** (`bert-base-uncased`) on the Amazon Polarity dataset for binary sentiment classification (Positive / Negative). Beyond classification, the project focuses heavily on **model interpretability** using Attention Visualization, SHAP, and LIME.

---

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 93.6%  |
| Precision | 93.1%  |
| Recall    | 94.5%  |
| F1-Score  | 93.8%  |

---

## Project Structure

```
sentiment-analysis-with-BERT/
│
├── sentiment-analysis-with-BERTipynb   # Main notebook (all code + outputs)
│
├── confusion_matrix.png              # Test set confusion matrix
├── training_curves.png               # Loss, F1 & accuracy curves
├── eda_plots.png                     # Label distribution + review length
├── methodology_flowchart.png         # End-to-end pipeline diagram
├── shap_lime_comparison.png          # SHAP vs LIME runtime & token importance
│
├── lime_plots/                       # LIME explanations (20 samples)
│   ├── lime_01.png
│   ├── lime_02.png
│   └── ...
│
├── error_analysis/                   # LIME diagnosis of misclassified samples
│   ├── error_1.png
│   └── ...
│
└── README.md
```

---

## Pipeline Summary

```
Amazon Polarity Dataset (3.6M reviews)
        ↓
Data Subset — 5000 train / 1000 test (seed=42)
        ↓
Preprocessing — title + content concat
        ↓
Tokenization — BertTokenizer, max_length=128
        ↓
Fine-tuning — bert-base-uncased, 2 epochs
        ↓
Evaluation — Accuracy, Precision, Recall, F1, Confusion Matrix
        ↓
Attention Visualization — Layer 1 Head 1 & Layer 6 Head 4
        ↓
  ┌─────────────┐     ┌─────────────┐
  │    SHAP     │     │    LIME     │
  │ (20 samples)│     │ (20 samples)│
  └──────┬──────┘     └──────┬──────┘
         └────────┬──────────┘
                  ↓
        SHAP vs LIME Comparison
                  ↓
         Error Analysis (5 samples)
```

---

## Setup & Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/nlp-23f-0022-assignment-4.git
cd nlp-23f-0022-assignment-4

# Install dependencies (run in notebook or terminal)
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4
pip install transformers==4.38.2 accelerate==0.27.2 peft==0.9.0 \
            datasets==2.18.0 scikit-learn==1.4.2 shap==0.44.1 lime==0.2.0.1
```

> **Note:** A CUDA-capable GPU is strongly recommended. The notebook was tested on an NVIDIA P100 16GB (Kaggle environment, CUDA 12.1).

---

## How to Run

1. Open `nlp-23f-0022-assignment-4.ipynb` in **Kaggle**, **Google Colab**, or a local Jupyter environment with GPU.
2. Run all cells in order — the notebook is self-contained.
3. Output files (plots, LIME images, error analysis) are saved automatically to the working directory.

---

## Explainability Methods

### Attention Visualization
BERT's self-attention weights are extracted and visualized as heatmaps for:
- **Layer 1, Head 1** — early syntactic patterns (broad, diffuse attention)
- **Layer 6, Head 4** — semantic focus (concentrated on sentiment words)

### SHAP (SHapley Additive exPlanations)
- Uses `shap.PartitionExplainer` with a `shap.maskers.Text` masker
- Computes exact Shapley values at **sub-word token level**
- Run on 20 test samples
- Output: signed contribution per token (positive = pushes toward Positive class)

### LIME (Local Interpretable Model-agnostic Explanations)
- Uses `LimeTextExplainer` with `num_features=15`, `num_samples=300`
- Explains predictions at **whole word level**
- Run on the same 20 test samples as SHAP
- Output: feature weight per word, saved as bar charts

### SHAP vs LIME Comparison

| Criterion      | SHAP                        | LIME                              |
|----------------|-----------------------------|-----------------------------------|
| Granularity    | Sub-word token level        | Whole word level                  |
| Faithfulness   | High (exact Shapley values) | Approximate (local linear model)  |
| Stability      | High (deterministic)        | Moderate (sampling-based)         |
| Runtime        | ~3x slower than LIME        | Faster                            |
| Readability    | Moderate                    | High (human-friendly)             |
| Scope          | Local + global              | Local only                        |

---

## Error Analysis

Batch predictions were run on all 1,000 test samples. The 5 most representative misclassified examples were analyzed with LIME to identify failure patterns:

- **Sarcasm & irony** — positive vocabulary in sarcastic context fools the model
- **Mixed sentiment** — reviews praising one aspect while criticizing another
- **Complex negation** — double negation or end-of-sentence negation
- **Very short reviews** — insufficient context for confident prediction

---

## Environment

| Component     | Version                  |
|---------------|--------------------------|
| Python        | 3.10+                    |
| PyTorch       | 2.2.2 (cu121)            |
| Transformers  | 4.38.2                   |
| PEFT          | 0.9.0                    |
| Datasets      | 2.18.0                   |
| Scikit-learn  | 1.4.2                    |
| SHAP          | 0.44.1                   |
| LIME          | 0.2.0.1                  |
| NumPy         | 1.26.4                   |
| GPU           | NVIDIA P100 16GB         |
| CUDA          | 12.1                     |

---
REPO LINK: https://github.com/Ehmad-7/sentiment-analysis-with-BERT.git
