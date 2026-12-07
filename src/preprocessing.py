
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "set2_employee_attrition.csv"

TARGET = "attrition"


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Normalize column names
    df.columns = df.columns.str.strip()

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Information:")
    print(df.info())

    print("\nSummary Statistics:")
    print(df.describe(include="all"))

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    return df


def perform_eda(df):
    # Attrition distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET)
    plt.title("Employee Attrition Distribution")
    plt.savefig("artifacts/attrition_distribution.png")
    plt.show()

    # Department vs attrition, if department exists
    department_col = next(
        (c for c in df.columns if c.lower() == "department"),
        None
    )

    if department_col:
        plt.figure(figsize=(8, 5))
        sns.countplot(
            data=df,
            x=department_col,
            hue=TARGET
        )
        plt.title("Department vs Employee Attrition")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig("artifacts/department_attrition.png")
        plt.show()


def prepare_data(df):
    if TARGET not in df.columns:
        raise ValueError("Target column 'attrition' not found")

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=[TARGET])

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(str).str.strip().str.lower()

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["int64", "float64"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return X, y, preprocessor
