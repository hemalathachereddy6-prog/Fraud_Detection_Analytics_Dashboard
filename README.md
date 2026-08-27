# Fraud Detection Analytics Dashboard

An educational fraud analytics project using Python, Pandas, Scikit-learn, Plotly, and Streamlit.

## Features
- Data loading and basic cleaning
- Fraud/legitimate transaction KPIs
- Exploratory transaction visualizations
- Random Forest classification
- Accuracy, precision, recall, F1-score, and confusion matrix
- Interactive Streamlit dashboard
- CSV upload support

## Project Files
- `app.py` – Streamlit dashboard
- `data_preprocessing.py` – data cleaning and feature preparation helpers
- `model.py` – Random Forest training, evaluation, and prediction
- `source_code.ipynb` – notebook version of the main workflow
- `dataset.csv` – sample dataset included for demonstration
- `requirements.txt` – Python dependencies
- `README.md` – project documentation

## Dataset Format
The included sample dataset uses these fields:
- `Time`
- `Amount`
- `V1`, `V2`, `V3`, `V4`
- `Class` (0 = legitimate, 1 = fraudulent)

For the final academic project, replace `dataset.csv` with your actual approved fraud-detection dataset and update the feature description if its columns differ.

## Run the Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model
The main model is a Random Forest classifier with `class_weight='balanced'` to help handle class imbalance. An 80:20 stratified train/test split is used by default.
