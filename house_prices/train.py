import os
from typing import Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from house_prices.preprocess import preprocess_data
def build_model(df: pd.DataFrame) -> Dict[str, float]:
<<<<<<< HEAD
    """
    Train a Linear Regression model for house prices.

    Steps:
    - Split features and target
    - Preprocess training and testing data
    - Train LinearRegression model
    - Evaluate using RMSE
    - Save model, encoder, and imputer

    Args:
        df (pd.DataFrame): The input dataframe containing features and target.

    Returns:
        dict: Model performance metrics, e.g., {"rmse": 0.18}.
    """
=======
>>>>>>> a736287d9d1c4f2d7d77235a6aaa670677f42e5a
    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train_prepared, encoder, num_imputer = preprocess_data(X_train, fit=True)
    X_test_prepared, _, _ = preprocess_data(
        X_test, fit=False, encoder=encoder, num_imputer=num_imputer
    )
    model = LinearRegression()
    model.fit(X_train_prepared, y_train)
    y_pred = model.predict(X_test_prepared)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    if not os.path.exists("../models"):
        os.makedirs("../models")
    joblib.dump(model, "../models/model.joblib")
    joblib.dump(encoder, "../models/encoder.joblib")
    joblib.dump(num_imputer, "../models/num_imputer.joblib")
    return {"rmse": rmse}
