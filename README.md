# CENG313 Data Science Project - Eedi: Mining Misconceptions in Mathematics

> Note: *Competition closed — evaluated on a held-out split.*

## Team Members
* **Group ID:** GROUP24 (`GROUP24_CENG313`)
* Şevket Berat Tetik - 23118080062 - [@beratetikk](https://github.com/beratetikk)
* Alperen Örene - 23118080006 - [@AlperenOrene](https://github.com/AlperenOrene)

## 1. Competition & Dataset Overview
* **Kaggle Competition:** [Eedi - Mining Misconceptions in Mathematics](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
* **Problem Description:** Predicting the specific mathematical misconception associated with each incorrect distractor option in multiple-choice diagnostic questions, evaluated using **MAP@25**.
* **Dataset Files:**
  * `train.csv`: Diagnostic questions, 4 answer choices (A-D), correct answer label, and target `MisconceptionId` for each distractor.
  * `test.csv`: Unlabeled test questions for generating top-25 misconception predictions.
  * `misconception_mapping.csv`: Mapping of 2,587 unique `MisconceptionId` values to their natural language descriptions (`MisconceptionName`).
  * `sample_submission.csv`: Required submission format evaluated with **MAP@25**.

## 2. Project Structure
```text
GROUP24_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    └── utils.py
```

## 3. Approach & Methodology
* **Assignment 1 (EDA & Baselines):** Exploratory Data Analysis on question/distractor distributions, missing target analysis, duplicate checks, and text length statistics with written interpretations. Implementation of **Most Frequent (Top 25)**, **CountVectorizer (Bag-of-Words) + Cosine Similarity**, and **TF-IDF + Cosine Similarity** baseline retrieval models.
* **Held-Out Evaluation:** *Competition closed — evaluated on a held-out split.* We hold out **20% of valid labeled distractors from `train.csv`** (`random_state=42`, 874 validation samples) and evaluate all models using the official **MAP@25** metric alongside **Recall@1**, **Recall@5**, and **Recall@25**.
* **Assignment 2 (Proposed Solution):**
  * **Math Text Cleaning & Structured Queries (`src/data.py`):** Cleaned noisy LaTeX math delimiters while preserving algebraic content, and combined `SubjectName`, `ConstructName`, `QuestionText`, `CorrectAnswerText`, and `DistractorText` into `clean_full_text`.
  * **Zero-Shot Dense Retrieval (`src/models.py`):** Evaluated pre-trained Sentence Transformer Bi-Encoders (`sentence-transformers/all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`) using normalized cosine similarity.
  * **Contrastive Fine-Tuning (`src/models.py`):** Fine-tuned `BAAI/bge-small-en-v1.5` strictly on the 80% training split (`3,496` pairs, zero validation leakage) for 5 epochs (`batch_size=32`, `AdamW`, `lr=2e-5`) using **InfoNCE (in-batch negatives)** loss (`FineTunedBiEncoderModel`).
  * **Hybrid Retrieval & Error Analysis (`src/models.py`, `src/utils.py`):** Combined row-wise normalized Fine-Tuned Bi-Encoder scores with cleaned TF-IDF scores (`HybridRetrievalModel`, tuned over `alpha` from `0.0` to `1.0`, peaking at `alpha=0.95`), followed by subject-level performance breakdown and hard failure-case inspection.

## 4. Results Comparison & Leaderboard Benchmark

| Model | Validation MAP@25 (20% Held-out Split) | Recall@25 | Kaggle Public Score |
| :--- | :---: | :---: | :---: |
| Baseline 0 (Most Frequent Top 25) | 0.0363 | 0.1213 | N/A (Held-out split) |
| Baseline 1 (BoW / CountVectorizer + Cosine Similarity) | 0.1286 | 0.3924 | N/A (Held-out split) |
| Baseline 2 (TF-IDF + Cosine Similarity) | 0.1392 | 0.4314 | N/A (Held-out split) |
| TF-IDF (Cleaned Structured Text) | 0.1384 | 0.4336 | N/A (Held-out split) |
| Zero-Shot Bi-Encoder (bge-small-en-v1.5) | 0.1488 | 0.4851 | N/A (Held-out split) |
| Zero-Shot Bi-Encoder (all-MiniLM-L6-v2) | 0.1751 | 0.5584 | N/A (Held-out split) |
| Fine-Tuned Bi-Encoder (bge-small-en-v1.5) | 0.2603 | 0.7654 | N/A (Held-out split) |
| **Proposed Solution (Hybrid Fine-Tuned BGE + TF-IDF, alpha=0.95)** | **0.2668** | **0.7700** | N/A (Held-out split) |

* **Note on Baseline Re-evaluation:** Initial Assignment 1 runs reported `0.1292` (CountVectorizer) and `0.1389` (TF-IDF); re-evaluating all models under the unified `full_text` format (including `CorrectAnswerText`) in `assignment2_solution.ipynb` gives `0.1286` and `0.1392` on the exact same 874-sample split.
* **Comparison with Top Public Scores:** On the Kaggle competition leaderboard, top solutions using large 14B-72B fine-tuned LLMs and multi-stage rerankers score around **0.45 - 0.65+**, while simple lexical baselines score around **0.10 - 0.15**. Our lightweight 33M-parameter hybrid model (**0.2668 MAP@25**, **77.00% Recall@25**) nearly doubles our TF-IDF baseline (**0.1392**) on a single free Colab T4 GPU, putting us about **0.18 - 0.38 points below** the top leaderboard ensembles.
## 5. How to Download the Data & Run the Notebooks

1. **Download the Data:**
   * Go to the [Kaggle Competition Data Page](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/data), accept the competition rules, and download `train.csv`, `test.csv`, `misconception_mapping.csv`, and `sample_submission.csv`.
   * Place the CSV files in the working directory (or inside a `data/` folder). *Per course rules, raw CSV data files are excluded via `.gitignore` and not committed to the repository.*
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Notebooks:**
   * **Assignment 1:** Open `assignment1_eda_baseline.ipynb` in Google Colab or Jupyter Notebook, ensure `src/` and the dataset CSV files are in the working directory (or `data/`), and click **Restart & Run All**.
   * **Assignment 2:** Open `assignment2_solution.ipynb` in Google Colab with **T4 GPU** enabled (`Runtime -> Change runtime type -> T4 GPU`), ensure `src/` and the dataset CSV files are available, and click **Restart & Run All**.

## 6. Progress Logs
* **Step 1:** Repository created, modular folder structure (`src/`, `requirements.txt`, `.gitignore`) and `README.md` initialized.
* **Step 2:** Implemented data loading, missing value summary, and wide-to-long distractor formatting in `src/data.py`.
* **Step 3:** Implemented visualization utilities and the `MAP@25` evaluation metric in `src/utils.py`; completed Exploratory Data Analysis (EDA) with written interpretations in `assignment1_eda_baseline.ipynb`.
* **Step 4:** Implemented `MostFrequentBaseline` and `TextSimilarityBaseline` (CountVectorizer & TF-IDF) in `src/models.py`, evaluated all baseline models on a 20% held-out validation split, tagged `assignment1`, and transferred the repository to `ceng313-2026`.
* **Step 5:** Updated `requirements.txt` (`torch`, `sentence-transformers`) and added LaTeX delimiter cleaning and structured query formatting (`clean_full_text`) to `src/data.py`.
* **Step 6:** Added `Recall@K`, `evaluate_predictions`, model comparison plots, and error analysis helpers to `src/utils.py`.
* **Step 7:** Implemented `DenseRetrievalModel`, `FineTunedBiEncoderModel` (contrastive InfoNCE loss), and `HybridRetrievalModel` in `src/models.py`, and fixed tokenizer compatibility for `sentence-transformers`.
* **Step 8:** Trained and evaluated all Assignment 2 models on Google Colab (T4 GPU), tuned the hybrid weight (`alpha=0.95`), and completed subject-level and hard-case error analysis in `assignment2_solution.ipynb`.
* **Step 9:** Updated `README.md` with final Assignment 2 methodology, results, and run instructions, and published the `assignment2` release tag.

## 7. Validation & Submission History

| Date | Evaluation Method | Description | Score (MAP@25) |
| :--- | :--- | :--- | :---: |
| 11 Nov 2026 | Held-out Split (20%) | Assignment 1 Most Frequent (Top 25) Baseline | 0.0363 |
| 11 Nov 2026 | Held-out Split (20%) | Assignment 1 CountVectorizer Baseline (initial run) | 0.1292 |
| 11 Nov 2026 | Held-out Split (20%) | Assignment 1 TF-IDF Baseline (initial run) | 0.1389 |
| 26 Dec 2026 | Held-out Split (20%) | Assignment 2 Re-evaluated Baselines (CountVec / TF-IDF on updated `full_text`) | 0.1286 / 0.1392 |
| 26 Dec 2026 | Held-out Split (20%) | Assignment 2 Zero-Shot Bi-Encoder (`bge-small-en-v1.5`) | 0.1488 |
| 26 Dec 2026 | Held-out Split (20%) | Assignment 2 Zero-Shot Bi-Encoder (`all-MiniLM-L6-v2`) | 0.1751 |
| 26 Dec 2026 | Held-out Split (20%) | Assignment 2 Fine-Tuned Bi-Encoder (`bge-small-en-v1.5`) | 0.2603 |
| 26 Dec 2026 | Held-out Split (20%) | Assignment 2 Hybrid Fine-Tuned BGE + TF-IDF (`alpha=0.95`) | **0.2668** |
