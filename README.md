# Fraud Detection Analytics Dashboard

An educational fraud analytics project using **Python, Pandas, Scikit-learn, Plotly, and Streamlit**.

## Features

- Data loading and basic cleaning
- Fraud/legitimate transaction KPIs
- Exploratory transaction visualizations
- Random Forest classification
- Accuracy, precision, recall, F1-score, and confusion matrix
- Interactive Streamlit dashboard
- CSV upload support

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas |
| Machine learning | Scikit-learn (Random Forest) |
| Visualization | Plotly |
| Dashboard | Streamlit |

## Project Files

- `app.py` – Streamlit dashboard
- `data_preprocessing.py` – data cleaning and feature preparation helpers
- `model.py` – Random Forest training, evaluation, and prediction
- `source_code.ipynb` – notebook version of the main workflow
- `dataset.csv` – sample dataset included for demonstration
- `requirements.txt` – Python dependencies
- `README.md` – project documentation

### Project Documents

- `Fraud_Detection_Project_Report.pdf` – project report
- `Fraud_Detection_Algorithm_and_Dataset.pdf` – algorithm and dataset description
- `Fraud_Detection_Analytics_Dashboard.pdf` – project presentation/overview

## Dataset Format

The included sample dataset uses these fields:

| Column | Description |
|---|---|
| `Time` | Transaction time |
| `Amount` | Transaction amount |
| `V1`, `V2`, `V3`, `V4` | Anonymized numeric features |
| `Class` | `0` = legitimate, `1` = fraudulent |

For the final academic project, replace `dataset.csv` with your actual approved fraud-detection dataset and update the feature description if its columns differ.

## Run the Dashboard

```bash
git clone https://github.com/hemalathachereddy6-prog/Fraud_Detection_Analytics_Dashboard.git
cd Fraud_Detection_Analytics_Dashboard
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. You can also upload your own CSV file from the dashboard.

## Model

The main model is a **Random Forest classifier** with `class_weight='balanced'` to help handle class imbalance. An **80:20 stratified train/test split** is used by default.

The model is evaluated with accuracy, precision, recall, F1-score and a confusion matrix. Because fraud cases are rare, precision, recall and F1-score are more informative than accuracy alone.

## Workflow

1. Load the dataset (`dataset.csv` or an uploaded CSV)
2. Clean the data and prepare features
3. Calculate fraud/legitimate KPIs and explore the transactions with charts
4. Train the Random Forest classifier
5. Evaluate the model and view the results in the Streamlit dashboard

## Author

**Chereddy Hemalatha**
B.Tech CSE (AIML), Tirumala Engineering College
[LinkedIn](https://www.linkedin.com/in/hemalatha-chereddy-0551452a9/)
