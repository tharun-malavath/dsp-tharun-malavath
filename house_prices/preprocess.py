import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple


def preprocess_data(
    df: pd.DataFrame,
    fit: bool = True,
    encoder: OneHotEncoder = None,
    num_imputer: SimpleImputer = None,
) -> Tuple[pd.DataFrame, OneHotEncoder, SimpleImputer]:
    """
    Preprocess the input dataframe:
    - Split numeric/categorical columns
    - Impute missing numeric values
    - One-hot encode categorical columns

    Returns:
        X_prepared: Preprocessed dataframe
        encoder: fitted OneHotEncoder
        num_imputer: fitted SimpleImputer
    If fit=False, use existing encoder and imputer (for inference)
    """

    # Identify numeric and categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns
    num_cols = df.select_dtypes(exclude=["object"]).columns

    # Numeric imputer
    if fit:
        num_imputer = SimpleImputer(strategy="mean")
        df_num = pd.DataFrame(
            num_imputer.fit_transform(df[num_cols]),
            columns=num_cols,
            index=df.index,
        )
    else:
        df_num = pd.DataFrame(
            num_imputer.transform(df[num_cols]),
            columns=num_cols,
            index=df.index,
        )

    # Categorical encoder
    if fit:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(df[cat_cols])
        df_cat = pd.DataFrame(
            encoder.transform(df[cat_cols]),
            columns=encoder.get_feature_names_out(cat_cols),
            index=df.index,
        )
    else:
        df_cat = pd.DataFrame(
            encoder.transform(df[cat_cols]),
            columns=encoder.get_feature_names_out(cat_cols),
            index=df.index,
        )

    # Combine numeric and categorical
    X_prepared = pd.concat(
        [df_num.reset_index(drop=True), df_cat.reset_index(drop=True)], axis=1
    )

    return X_prepared, encoder, num_imputer
