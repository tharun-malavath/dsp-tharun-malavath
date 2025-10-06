import joblib
import pandas as pd
from typing import Any

from house_prices.preprocess import preprocess_data


def make_predictions(df: pd.DataFrame) -> Any:
    """
    Run inference using a trained model and preprocessor.

    Args:
        df (pd.DataFrame): New unseen data.

    Returns:
        np.ndarray: Model predictions.
    """
    # Load saved model and preprocessors
    model = joblib.load("../models/model.joblib")
    encoder = joblib.load("../models/encoder.joblib")
    num_imputer = joblib.load("../models/num_imputer.joblib")

    # Preprocess new data
    X_prepared, _, _ = preprocess_data(
        df, fit=False, encoder=encoder, num_imputer=num_imputer
    )

    # Make predictions
    predictions = model.predict(X_prepared)
    return predictions
