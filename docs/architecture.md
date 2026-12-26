# FNFC MLOps â€” System Architecture

## Machine Learning and Deployment

```mermaid
flowchart TD
    A[FNFC Dataset] --> B[EDA and Preprocessing]
    B --> C[TF-IDF Features]
    C --> D[Logistic Regression and LinearSVC]
    D --> E[Model Evaluation]
    E --> F[MLflow Tracking]
    F --> G[Model Registry - Champion]
    G --> H[FastAPI]
    H --> I[Prediction: Functional or Non-Functional]

    J[Docker Compose] --> F
    J --> H
```


## CI/CD Architecture

```mermaid
flowchart TD
    A[Developer pushes to GitHub] --> B[GitHub Repository]
    B --> C[GitHub Actions]
    C --> D[Python Tests]
    D --> E[Docker Build]
    E --> F[GitHub Container Registry]

    B --> G[GitHub Webhook]
    G --> H[Cloudflare Tunnel]
    H --> I[Secure Webhook Proxy]
    I --> J[Jenkins Controller]
    J --> K[Dedicated Jenkins Agent]
    K --> L[Python Tests and Docker Build]
    L --> M[Docker-in-Docker Engine]
```
