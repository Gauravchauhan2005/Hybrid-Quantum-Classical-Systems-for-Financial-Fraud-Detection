# Hybrid Quantum-Classical Fraud Detection

A portfolio-ready fraud-risk analytics application that compares classical machine-learning models, a quantum support vector machine (QSVM), and a hybrid ensemble. The project presents model performance, quantum-kernel insights, and explainability through a polished Streamlit dashboard.

> The dashboard is an interactive demonstration built from the project's experiment results. It is not financial advice or a production fraud-decisioning system.

## Live demo

After deployment, add your public application link here:

`https://YOUR-STREAMLIT-APP.streamlit.app`

## What this project demonstrates

- Classical fraud classifiers including Extra Trees, Random Forest, XGBoost, LightGBM, Gradient Boosting, and Logistic Regression.
- Quantum machine learning using Qiskit feature maps and an 8-qubit QSVM simulation.
- A hybrid ensemble that combines classical and quantum predictions.
- Evaluation through F1, precision, recall, ROC AUC, PR AUC, false positives, false negatives, and cost.
- Explainability with SHAP-style feature attribution and interactive visual analysis.
- A responsive Streamlit interface for live CSV uploads, risk monitoring, model comparison, and quantum insights.

## Dashboard preview

The dashboard includes five focused views:

| View | Purpose |
| --- | --- |
| Overview | Portfolio-level KPIs and model scorecards |
| Live Detection | CSV upload and a synthetic transaction demo |
| Model Analysis | Performance, cost, and error comparisons |
| Quantum Insights | QSVM architecture, quantum kernel, and qubit trade-offs |
| Explainability | Feature importance and SHAP-style dependence analysis |

## Architecture

```text
Credit-card transactions
        |
        +--> Classical ML models (RF, XGBoost, Extra Trees, ...)
        |
        +--> Quantum feature map --> QSVM simulation
        |
        +--> Hybrid ensemble --> Risk score and model evaluation
                                      |
                                      +--> Streamlit dashboard
```

## Run locally

### Dashboard only (recommended)

```bash
git clone https://github.com/Gauravchauhan2005/Hybrid-Quantum-Classical-Systems-for-Financial-Fraud-Detection.git
cd Hybrid-Quantum-Classical-Systems-for-Financial-Fraud-Detection
python -m venv .venv
```

Activate the environment, then install and run the dashboard:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

### Full experimentation pipeline

The root dependency file supports the broader training and experimentation workflow, including Qiskit, XGBoost, LightGBM, SHAP, and Optuna:

```bash
pip install -r requirements.txt
python main.py --skip-quantum
```

The optional source dataset is the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Place `creditcard.csv` in `data/` to run the data-dependent workflow. The dashboard can be explored without it.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Select **Create app** and choose this repository and branch.
4. Set the entrypoint file to `dashboard/app.py`.
5. In **Advanced settings**, select Python 3.12 and choose a memorable app URL.
6. Click **Deploy**.

Community Cloud detects `dashboard/requirements.txt` because it is next to the entrypoint. The root `.streamlit/config.toml` is also applied automatically.

## Repository structure

```text
.
|- dashboard/
|  |- app.py                 # Streamlit application
|  `- requirements.txt       # Lightweight Cloud dependencies
|- src/                      # Fraud-detection pipeline modules
|- data/                     # Local dataset location (not committed)
|- models/                   # Local trained artifacts
|- reports/                  # Evaluation outputs
|- images/                   # Visual assets and analysis charts
|- .streamlit/config.toml    # Streamlit configuration
|- requirements.txt          # Full research/training environment
`- main.py                   # Pipeline entry point
```

## Technologies

Python, Streamlit, Plotly, Pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Qiskit, and Qiskit Machine Learning.

## Resume description

> Built and deployed a hybrid quantum-classical fraud detection dashboard using Streamlit, Plotly, Qiskit, and machine-learning ensembles; delivered interactive risk scoring, model evaluation, quantum-kernel analytics, and explainability workflows.

## License

Released under the [MIT License](LICENSE).
