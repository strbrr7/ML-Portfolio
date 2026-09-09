from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


TARGET_COL = "Exited"
DROP_COLUMNS = ["id", "CustomerId", "Surname"]
GENDER_MAP = {"Female": 1, "Male": 0}


def split_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into training and validation sets.

    Args:
        df: Input dataframe.

    Returns:
        Training and validation dataframes.
    """
    return train_test_split(
        df,
        train_size=0.8,
        random_state=12,
        stratify=df[TARGET_COL],
    )


def prepare_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target, remove unnecessary columns.

    Args:
        df: Input dataframe.

    Returns:
        Feature dataframe and target series.
    """
    target = df[TARGET_COL].copy()
    features = df.drop(columns=[TARGET_COL] + DROP_COLUMNS).copy()

    return features, target


def scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Scale numerical features using MinMaxScaler.

    Args:
        train_df: Training features.
        val_df: Validation features.

    Returns:
        Scaled training data, validation data and fitted scaler.
    """
    numeric_cols = train_df.select_dtypes(include=np.number).columns.tolist()

    scaler = MinMaxScaler()
    scaler.fit(train_df[numeric_cols])

    train_df[numeric_cols] = scaler.transform(train_df[numeric_cols])
    val_df[numeric_cols] = scaler.transform(val_df[numeric_cols])

    return train_df, val_df, scaler


def encode_gender(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Encode Gender column.

    Args:
        train_df: Training features.
        val_df: Validation features.

    Returns:
        Updated training and validation data.
    """
    train_df["Gender"] = train_df["Gender"].map(GENDER_MAP)
    val_df["Gender"] = val_df["Gender"].map(GENDER_MAP)

    return train_df, val_df


def one_hot_encode(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, OneHotEncoder]:
    """
    Apply One-Hot Encoding to categorical features.

    Args:
        train_df: Training features.
        val_df: Validation features.

    Returns:
        Encoded training data, validation data and fitted encoder.
    """
    categorical_cols = train_df.select_dtypes(include="object").columns.tolist()

    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoder.fit(train_df[categorical_cols])

    encoded_cols = encoder.get_feature_names_out(categorical_cols)

    train_encoded = pd.DataFrame(
        encoder.transform(train_df[categorical_cols]),
        columns=encoded_cols,
        index=train_df.index,
    )

    val_encoded = pd.DataFrame(
        encoder.transform(val_df[categorical_cols]),
        columns=encoded_cols,
        index=val_df.index,
    )

    train_df = train_df.drop(columns=categorical_cols)
    val_df = val_df.drop(columns=categorical_cols)

    train_df = pd.concat([train_df, train_encoded], axis=1)
    val_df = pd.concat([val_df, val_encoded], axis=1)

    return train_df, val_df, encoder


def preprocess_data(
    raw_df: pd.DataFrame,
) -> Tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    List[str],
    MinMaxScaler,
    OneHotEncoder,
]:
    """
    Preprocess dataset for model training.

    Args:
        raw_df: Raw dataframe.

    Returns:
        X_train: Preprocessed training features.
        train_targets: Training target values.
        X_val: Preprocessed validation features.
        val_targets: Validation target values.
        input_cols: Feature names after preprocessing.
        scaler: Fitted MinMaxScaler.
        encoder: Fitted OneHotEncoder.
    """
    train_df, val_df = split_data(raw_df)

    X_train, train_targets = prepare_data(train_df)
    X_val, val_targets = prepare_data(val_df)

    X_train, X_val, scaler = scale_features(
        X_train,
        X_val,
    )

    X_train, X_val = encode_gender(
        X_train,
        X_val,
    )

    X_train, X_val, encoder = one_hot_encode(
        X_train,
        X_val,
    )

    input_cols = X_train.columns.tolist()

    return (
        X_train,
        train_targets,
        X_val,
        val_targets,
        input_cols,
        scaler,
        encoder,
    )


def preprocess_new_data(
    new_df: pd.DataFrame,
    scaler: MinMaxScaler,
    encoder: OneHotEncoder,
) -> pd.DataFrame:
    """
    Preprocess new data using fitted scaler and encoder.

    Args:
        new_df: New dataframe.
        scaler: Previously fitted MinMaxScaler.
        encoder: Previously fitted OneHotEncoder.

    Returns:
        Preprocessed dataframe ready for prediction.
    """
    data = new_df.copy()

    data = data.drop(columns=DROP_COLUMNS)

    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    data[numeric_cols] = scaler.transform(data[numeric_cols])

    data["Gender"] = data["Gender"].map(GENDER_MAP)

    categorical_cols = data.select_dtypes(include="object").columns.tolist()

    encoded = pd.DataFrame(
        encoder.transform(data[categorical_cols]),
        columns=encoder.get_feature_names_out(categorical_cols),
        index=data.index,
    )

    data = data.drop(columns=categorical_cols)
    data = pd.concat([data, encoded], axis=1)

    return data