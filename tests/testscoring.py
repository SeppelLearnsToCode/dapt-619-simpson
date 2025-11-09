import joblib
import pandas as pd
import numpy as np

def test_scoring():
    model = joblib.load('models/linear_regression_pipeline.joblib')  # Adjust path
    df = pd.DataFrame({'eruptions': [1.5, 2.0, 3.0]})
    preds = model.predict(df[['eruptions']])

    # Test 1: predicted count matches input count
    assert len(preds) == len(df['eruptions'])
    # Test 2: all predictions are finite
    assert np.all(np.isfinite(preds))
    # Test 3: all predictions are positive
    assert np.all(preds > 0)
