from typing import Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split


def train_model(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    if 'Class' not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")

    X = df.drop(columns=['Class'])
    y = df['Class'].astype(int)
    X = pd.get_dummies(X, drop_first=False).fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'feature_columns': X.columns.tolist(),
    }
    return model, metrics, X_test, y_test, y_pred


def predict_transactions(model, df: pd.DataFrame, feature_columns):
    X = pd.get_dummies(df, drop_first=False)
    X = X.reindex(columns=feature_columns, fill_value=0).fillna(0)
    return model.predict(X)
