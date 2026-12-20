# Explainable & Responsible Credit-Risk Decision Support

Predicts good/bad credit risk on UCI Statlog German Credit (id=144) with global, local and counterfactual explanations, fairness analysis, drift monitoring and a Streamlit app.

## Structure
- `notebook.ipynb`: full analysis (seed 42)
- `models/`: saved pipeline (`final_pipeline_rf.joblib`, `baseline_pipeline_lr.joblib`) + `model_meta.json`
- `app.py`: Streamlit app (loads saved pipeline, no retraining)
- `MODEL_CARD.md`, `REPORT.pdf`
- `logs/audit_log.csv`: created at runtime

## Install
