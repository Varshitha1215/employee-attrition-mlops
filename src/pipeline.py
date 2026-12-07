
from prefect import flow, task

from src.preprocessing import (
    load_data,
    perform_eda,
    prepare_data
)

from src.train import train_models


# Component 1: Data Loading
@task(name="Data Loading")
def data_loading():
    df = load_data()
    print("Data loaded successfully")
    return df


# Component 2: Data Preprocessing
@task(name="Data Preprocessing")
def data_preprocessing(df):
    perform_eda(df)

    X, y, preprocessor = prepare_data(df)

    print("Preprocessing completed")
    print("Input shape:", X.shape)
    print("Target shape:", y.shape)

    return df


# Component 3: Model Training
@task(name="Model Training")
def model_training(df):
    results = train_models()
    print("Model training completed")
    return results


# Component 4: Model Evaluation
@task(name="Model Evaluation")
def model_evaluation(results):

    for result in results:
        print("\nModel:", result["name"])
        print("Accuracy:", result["accuracy"])
        print("Precision:", result["precision"])
        print("Recall:", result["recall"])
        print("F1 Score:", result["f1_score"])

    best = max(results, key=lambda x: x["f1_score"])

    print("\nBest Model:", best["name"])
    print("Best F1 Score:", best["f1_score"])


# Main Prefect Workflow
@flow(name="Employee Attrition Prediction Pipeline")
def employee_attrition_pipeline():

    df = data_loading()

    processed_df = data_preprocessing(df)

    results = model_training(processed_df)

    model_evaluation(results)


if __name__ == "__main__":
    employee_attrition_pipeline()
