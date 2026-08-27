import pandas as pd


def load_data(file_path: str = 'dataset.csv') -> pd.DataFrame:
    """Load transaction data from a CSV file."""
    return pd.read_csv(file_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for the transaction dataset."""
    data = df.copy()
    data = data.drop_duplicates().reset_index(drop=True)
    data = data.dropna(how='all')
    return data


def prepare_features(df: pd.DataFrame):
    """Return feature matrix X and target y for a dataset with a 'Class' column."""
    if 'Class' not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")

    X = df.drop(columns=['Class'])
    y = df['Class'].astype(int)

    # Convert categorical columns to numeric dummy variables when present.
    X = pd.get_dummies(X, drop_first=False)
    X = X.fillna(0)
    return X, y
