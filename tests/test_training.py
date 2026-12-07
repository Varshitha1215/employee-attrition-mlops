import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def test_model_training():
    X = pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50],
        "salary": [20000, 30000, 40000, 50000, 60000, 70000]
    })

    y = ["yes", "no", "yes", "no", "yes", "no"]

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)