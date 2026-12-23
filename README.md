# MLOps — Functional vs Non-Functional Requirements Classification

University MLOps project that classifies software-requirement statements as either **Functional** or **Non-Functional**. The current model stage uses reproducible preprocessing, TF-IDF features, and linear baseline classifiers.

## Team

- Manel Souissi
- Mohamed Raed Trifi

## Dataset and scope

The project uses the public **Functional Non-Functional Classification (FNFC)** dataset: <https://github.com/mahdikabootari/Software-Requirements>. It contains 7,060 software-requirement statements across 14 original classes.

This is public software-requirements data. It is **not confidential CONCEPT data**. Dataset CSV files are intentionally ignored by Git; place the downloaded source file at data/raw/FNFC.csv (Latin-1 encoding) before running the notebooks.

The binary task maps original class F to **Functional** and all remaining original classes to **Non-Functional**.

## Reproducible setup

From the repository root:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fnfc-eda --display-name "Python (FNFC EDA)"
jupyter lab
~~~

Use the Python (FNFC EDA) kernel in Jupyter/VS Code. The pinned versions in requirements.txt match the project virtual environment used for the recorded notebook outputs.

## Notebook execution order

1. notebooks/01_FNFC_EDA.ipynb — audits the raw FNFC dataset, distributions, duplicates, conflicts, lengths, and anomalies.
2. notebooks/02_FNFC_Preprocessing.ipynb — removes all rows in binary-label-conflicting normalized groups, deduplicates deterministic normalized keys, and writes data/processed/FNFC_clean.csv.
3. notebooks/03_FNFC_Model_Training.ipynb — makes a stratified 70/15/15 split, trains TF-IDF + Logistic Regression and TF-IDF + Linear SVC pipelines, selects on validation macro-F1, and writes local generated model artifacts under training/.

Run the notebooks in this order from a fresh kernel. The raw dataset is never overwritten.

## Current results

Preprocessing reduced 7,060 raw rows to 6,794 records by excluding 29 rows from 13 normalized text groups with contradictory binary labels and then removing 237 further duplicate normalized keys.

The training notebook uses random_state=42 and a stratified 70%/15%/15% train/validation/test split. It selects **LinearSVC** by validation macro-F1:

| Model | Validation macro-F1 | Validation accuracy |
| --- | ---: | ---: |
| Logistic Regression | 0.8002 | 0.8921 |
| LinearSVC (champion) | 0.8202 | 0.9097 |

The untouched test evaluation for the champion reports macro-F1 **0.8227** and accuracy **0.9108**. Because the Non-Functional class is the minority class, the notebook also reports its recall and F1 explicitly (test recall **0.7143**, F1 **0.6977**).

## Version-control policy

Notebooks, source code, dependency definitions, and documentation are versioned. Raw and processed CSV data, virtual environments, notebook caches, MLflow local state, and generated model binaries/metadata are ignored. The champion model is deliberately regenerated from the training notebook instead of committed as a binary artifact.
