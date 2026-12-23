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

## Local MLflow tracking and registry

The MLflow workflow is implemented in training/train_mlflow.py. It recreates the exact preprocessing output validation, stratified split, TF-IDF settings, classifiers, and validation-based champion rule from notebook 03.

MLflow metadata is stored in a local SQLite database at mlflow.db and artifacts are stored at the absolute file location mlruns/. Both locations are ignored by Git. The script configures those absolute locations itself, so run history, registry versions, and model artifacts remain usable after restarting the MLflow UI or a Python process.

Install dependencies and run the experiment from the repository root:

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python training\train_mlflow.py
~~~

The script creates or reuses the FNFC_Requirements_Classification experiment, creates one tracked run per candidate, selects the champion using validation macro-F1 only, evaluates only that champion on the test split, registers it as FNFC_Requirements_Classifier, and assigns its alias champion.

Start the local UI with the same persistent backend:

~~~powershell
$root = (Get-Location).Path.Replace('\', '/')
mlflow server --backend-store-uri "sqlite:///$root/mlflow.db" --registry-store-uri "sqlite:///$root/mlflow.db" --default-artifact-root "file:///$root/mlruns" --no-serve-artifacts --host 127.0.0.1 --port 5000
~~~

Open http://127.0.0.1:5000 in a browser. The command uses the same SQLite backend for experiment and registry metadata and the same absolute file artifact root. The training script does not require the UI to be running.

Verify registry loading and prediction from the alias using three invented, non-company requirements:

~~~powershell
python training\verify_mlflow_registry.py
~~~

This project pins MLflow 3.19.0. The scripts use the MLflow 3 supported mlflow.sklearn.log_model name argument and the MlflowClient registered-model alias API.

## FastAPI model serving

The FastAPI application in api/main.py loads the registered model URI models:/FNFC_Requirements_Classifier@champion through mlflow.pyfunc.load_model. It configures the same local SQLite tracking URI used by the MLflow scripts, caches the loaded model per process, and does not retrain or alter the registry.

Before starting the API, ensure the local MLflow database and artifacts exist by running the MLflow workflow above. Then start the service from the repository root:

~~~powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000/docs for the interactive API documentation.

In a second PowerShell window, test health and an invented example:

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{ text = "The system shall allow a user to export a PDF report." } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
~~~

Health returns HTTP 200 only when the champion registry entry and model both load. If the local registry or model artifacts are unavailable, health and prediction return HTTP 503 without exposing local paths or stack traces. Invalid prediction payloads return HTTP 422. Predictions include the model name, champion alias, and resolved registry version, but no probability is returned because the current LinearSVC champion does not expose predict_proba.

Run the isolated unit tests and the registry integration test separately:

~~~powershell
python -m pytest -q -m "not integration"
$env:RUN_MLFLOW_INTEGRATION = "1"
python -m pytest -q -m integration
~~~
