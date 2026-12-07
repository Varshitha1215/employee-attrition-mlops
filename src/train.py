
import os
import json
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import (
    load_data,
    perform_eda,
    prepare_data
)


os.makedirs("artifacts", exist_ok=True)
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Configure SQLite as MLflow backend
mlflow.set_tracking_uri(
    f"sqlite:///{BASE_DIR / 'mlflow.db'}"
)

mlflow.set_experiment(
    "Employee_Attrition_Prediction"
)
mlflow.set_experiment("Employee_Attrition_Prediction")


def train_models():
    df = load_data()
    perform_eda(df)

    X, y, preprocessor = prepare_data(df)

    # Use stratification to preserve class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        )
    }

    results = []

    positive_label = (
        "yes" if "yes" in y.unique()
        else sorted(y.unique())[0]
    )

    for name, classifier in models.items():

        model = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", classifier)
        ])

        with mlflow.start_run(run_name=name):

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(
                y_test, predictions,
                pos_label=positive_label,
                zero_division=0
            )
            recall = recall_score(
                y_test, predictions,
                pos_label=positive_label,
                zero_division=0
            )
            f1 = f1_score(
                y_test, predictions,
                pos_label=positive_label,
                zero_division=0
            )

            print("\nModel:", name)
            print("Accuracy:", accuracy)
            print("Precision:", precision)
            print("Recall:", recall)
            print("F1 Score:", f1)

            print("\nConfusion Matrix:")
            cm = confusion_matrix(
                y_test, predictions,
                labels=sorted(y.unique())
            )
            print(cm)

            print("\nClassification Report:")
            print(classification_report(
                y_test, predictions,
                zero_division=0
            ))

            # Save confusion matrix
            with open(
                f"artifacts/{name}_confusion_matrix.json",
                "w"
            ) as f:
                json.dump(cm.tolist(), f)

            # Log experiment parameters and metrics
            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", 0.25)
            mlflow.log_param("random_state", 42)

            mlflow.log_metrics({
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            })

            # Save trained model in MLflow
            
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                serialization_format="cloudpickle"
            )


            results.append({
                "name": name,
                "model": model,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            })

    # Select model with highest F1 score
    best = max(results, key=lambda x: x["f1_score"])

    joblib.dump(best["model"], "artifacts/best_model.joblib")

    # Save feature schema for FastAPI
    metadata = {
        "features": X.columns.tolist(),
        "positive_label": positive_label,
        "selected_model": best["name"]
    }

    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nBest Model:", best["name"])
    print("Best F1 Score:", best["f1_score"])

    with open("artifacts/results.json", "w") as f:
        json.dump([
            {k: v for k, v in result.items() if k != "model"}
            for result in results
        ], f, indent=4)

    return results


if __name__ == "__main__":
    train_models()
