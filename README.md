# MLOps â€” Functional vs Non-Functional Requirements Classification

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

1. notebooks/01_FNFC_EDA.ipynb â€” audits the raw FNFC dataset, distributions, duplicates, conflicts, lengths, and anomalies.
2. notebooks/02_FNFC_Preprocessing.ipynb â€” removes all rows in binary-label-conflicting normalized groups, deduplicates deterministic normalized keys, and writes data/processed/FNFC_clean.csv.
3. notebooks/03_FNFC_Model_Training.ipynb â€” makes a stratified 70/15/15 split, trains TF-IDF + Logistic Regression and TF-IDF + Linear SVC pipelines, selects on validation macro-F1, and writes local generated model artifacts under training/.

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

## Docker Compose deployment

The Compose stack provides three services:

- **mlflow** on port **5000**: persistent tracking, registry, and artifact service.
- **init**: an idempotent one-shot initializer that prepares data and registers the first champion when the registry is empty.
- **api** on port **8000**: FastAPI inference service that reaches MLflow at http://mlflow:5000 inside the Compose network.

The MLflow SQLite backend and artifact store are persisted in the named Docker volumes mlflow_db and mlflow_artifacts. The API resolves models:/FNFC_Requirements_Classifier@champion from the MLflow service; it does not use localhost, a host-side model file, or a model copied into the image.

### First-run data prerequisite

The repository deliberately does not contain any CSV data, and Docker does not embed local data files in the image. Before the first stack startup, obtain the public FNFC CSV from the [upstream public repository](https://github.com/mahdikabootari/Software-Requirements) and review/cite its upstream terms. The source repository describes its license informally, so this project does **not** download it automatically.

Place the file at data/raw/FNFC.csv with Latin-1 encoding:

~~~powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/mahdikabootari/Software-Requirements/main/FNFC.csv" -OutFile "data\raw\FNFC.csv"
~~~

The initialization service validates the expected public-source schema (text, class), 7,060 rows, and no missing values. It then reproducibly creates the ignored data/processed/FNFC_clean.csv, checks the known 13 conflicting normalized groups / 29 excluded rows, and trains/registers the champion. If the raw file is absent or fails validation, init fails clearly and the API remains unavailable (503); no model is fabricated.

### Build and start

~~~powershell
docker compose up --build -d
docker compose ps
docker compose logs -f init
~~~

On the first run, wait for init to report that MLflow champion initialization completed. During that period, the API may return 503, which is expected. Once the champion alias is registered:

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{ text = "The system shall allow a user to export a PDF report." } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body

docker compose exec api python training/verify_mlflow_registry.py
~~~

Open the FastAPI documentation at http://127.0.0.1:8000/docs and the MLflow UI at http://127.0.0.1:5000. The MLflow UI can be used to inspect the experiment and the FNFC_Requirements_Classifier registry alias.

### Persistence, restart, and shutdown

To verify persistence, keep the named volumes and restart the stack:

~~~powershell
docker compose down
docker compose up -d
docker compose logs init
Invoke-RestMethod http://127.0.0.1:8000/health
~~~

The initializer detects an existing champion alias and exits without retraining, while the registry version and artifacts remain available through the named volumes. Shut down with docker compose down. Do **not** use docker compose down -v unless intentionally resetting all MLflow history, registry entries, and artifacts.

## CI/CD: GitHub Actions, GHCR, and Jenkins

The GitHub Actions workflow at `.github/workflows/ci.yml` runs for pull requests targeting `develop`, pushes to `develop`, and manual dispatches. It checks out the triggering revision, installs the pinned project dependencies with Python 3.13, compiles the Python sources, runs the mocked unit tests, and builds the Docker image. The unit checks require neither the ignored dataset nor an MLflow database.

Only a successful **push to develop** logs into GHCR with the repository's `GITHUB_TOKEN` and publishes `ghcr.io/manelsouissi-ops/mlops-requirements-classification` with both `develop` and the full commit SHA as tags. Pull requests and manual dispatches build but do not publish. The job requests `contents: read` and `packages: write`; repository/organization Actions settings and the package's access settings must permit the token to publish. Configure branch protection separately if CI is to be required before merging. The image contains neither a dataset nor an initialized model registry; deployment still requires the Docker first-run procedure above.

The registry integration test is intentionally separate from CI's unit tests. To exercise it locally after provisioning the MLflow champion, run `RUN_MLFLOW_INTEGRATION=1 python -m pytest -q -m integration` on Linux, or use the PowerShell commands in the FastAPI section above. A passing CI run does not imply that registry initialization or end-to-end inference was tested.

### Jenkins setup

The `Jenkinsfile` defines checkout, a Python 3.13 virtual environment, dependency installation, source compilation, unit tests, and a Docker build when the agent has a working Docker CLI and daemon. It runs shell commands and therefore expects a Linux agent with `python3.13`, Git, and the Python venv support installed. An unavailable Docker daemon causes an explicit skipped-build message; configure a Docker-capable agent if the image build is required. Jenkins does not publish images.

Install Jenkins Pipeline and GitHub plugins, then configure a Pipeline job **Pipeline script from SCM** with this repository URL, branch specifier `*/develop`, and script path `Jenkinsfile`. For a multibranch job, restrict branch discovery to `develop`; the Jenkinsfile also rejects a non-develop `BRANCH_NAME`. The `githubPush()` trigger uses the GitHub plugin: configure the repository webhook to send push events to `https://<public-jenkins-url>/github-webhook/`, then run the job once so Jenkins registers its trigger and SCM configuration. Check the webhook delivery and Jenkins build log after a push to `develop`.

GitHub cannot send webhooks directly to a Jenkins instance accessible only at localhost. Use an organization-approved, authenticated HTTPS reverse proxy or webhook relay with a publicly reachable endpoint, or use a separately approved SCM polling configuration. A Jenkins agent needs access to a Docker daemon to build images; configure that access through your Jenkins administrator's approved mechanism. Docker daemon access grants substantial control over its host, so use a suitably isolated agent and avoid exposing the daemon publicly.

## Project Documentation

- [System Architecture](docs/architecture.md) â€” Machine Learning, deployment and CI/CD diagrams.
- [Jenkins Deployment Guide](docs/jenkins-deployment.md) â€” Jenkins controller, dedicated agent, Docker-in-Docker, TLS and GitHub webhook setup.

### Verified CI/CD Results

- GitHub Actions: tests and Docker builds passed.
- GitHub Container Registry: Docker image published successfully.
- Jenkins manual build #3: SUCCESS (10 unit tests passed).
- Jenkins automatic build #4: SUCCESS (triggered by GitHub push).
- Secure GitHub webhook: signature verification and automatic triggering validated.
