import pandas as pd
from src.preprocessing import prepare_data


def test_preprocessing():
    df = pd.DataFrame({
        "age": [25, 30, 35, 40],
        "salary": [20000, 30000, 40000, 50000],
        "department": ["Sales", "HR", "IT", "Sales"],
        "attrition": ["yes", "no", "yes", "no"]
    })

    X, y, preprocessor = prepare_data(df)

    transformed = preprocessor.fit_transform(X)

    assert len(X) == 4
    assert len(y) == 4
    assert transformed.shape[0] == 4