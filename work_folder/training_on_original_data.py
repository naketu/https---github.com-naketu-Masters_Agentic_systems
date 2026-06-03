import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

import numpy as np
import json
from pathlib import Path

from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from catboost import CatBoostClassifier, CatBoostRegressor


def detect_feature_types(df: pd.DataFrame, categorical_unique_threshold: int = 150) -> dict:
    """
    Detect numerical and categorical features in a pandas DataFrame.

    Rules:
    - Non-numeric columns are treated as categorical.
    - Boolean columns are treated as categorical.
    - Numeric columns with fewer than `categorical_unique_threshold`
      unique non-null values are treated as categorical.
    - Remaining numeric columns are treated as numerical.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    categorical_unique_threshold : int, default=15
        Numeric columns with unique values below this threshold
        will be classified as categorical.

    Returns
    -------
    dict
        {
            "numerical_features": [...],
            "categorical_features": [...]
        }
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("`df` must be a pandas DataFrame.")

    numerical_features = []
    categorical_features = []

    for column in df.columns:
        series = df[column]

        if is_bool_dtype(series):
            categorical_features.append(column)
        elif is_numeric_dtype(series):
            if series.nunique(dropna=True) < categorical_unique_threshold:
                categorical_features.append(column)
            else:
                numerical_features.append(column)
        else:
            categorical_features.append(column)

    return {
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
    }



def fit_catboost_auto(
    df,
    numerical_features,
    categorical_features,
    y,
    test_size=0.2,
    random_seed=42,
    classification_unique_threshold=15,
):
    """
    Fit a CatBoost model with automatic task detection.

    Task detection:
    - multilabel classification: target cells contain list/tuple/set/ndarray labels
    - classification: non-numeric target or numeric target with <= classification_unique_threshold unique values
    - regression: numeric target with > classification_unique_threshold unique values

    Returns:
        {
            "model": trained CatBoost model,
            "task_type": detected task type,
            "metric_name": "F1" or "MAE",
            "train_metric": metric value on train,
            "test_metric": metric value on test
        }
    """

    def _dedupe(items):
        seen = set()
        result = []
        for item in items:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result

    def _is_multilabel_target(series):
        for value in series:
            if value is None:
                continue
            if isinstance(value, (list, tuple, set, np.ndarray)):
                return True
            if pd.isna(value):
                continue
            return False
        return False

    if y not in df.columns:
        raise ValueError(f"Target column '{y}' was not found in the dataframe.")

    numerical_features = [col for col in _dedupe(numerical_features) if col != y]
    categorical_features = [
        col for col in _dedupe(categorical_features)
        if col != y and col not in numerical_features
    ]
    feature_columns = numerical_features + categorical_features

    if not feature_columns:
        raise ValueError("No feature columns were provided.")

    missing_columns = [col for col in feature_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"These feature columns are missing in the dataframe: {missing_columns}")

    data = df[feature_columns + [y]].dropna(subset=[y]).copy()
    if len(data) < 2:
        raise ValueError("Not enough rows with non-missing target values to train a model.")

    X = data[feature_columns]
    target = data[y]
    cat_features = categorical_features if categorical_features else None

    if _is_multilabel_target(target):
        task_type = "multilabel_classification"
        mlb = MultiLabelBinarizer()
        y_encoded = mlb.fit_transform(
            target.apply(lambda v: list(v) if isinstance(v, (set, tuple, np.ndarray)) else v)
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_seed
        )

        model = CatBoostClassifier(
            loss_function="MultiLogloss",
            verbose=False,
            allow_writing_files=False,
            random_seed=random_seed,
        )
        model.fit(X_train, y_train, cat_features=cat_features)

        train_pred = np.asarray(model.predict(X_train))
        test_pred = np.asarray(model.predict(X_test))

        if np.issubdtype(train_pred.dtype, np.floating):
            train_pred = (train_pred >= 0.5).astype(int)
            test_pred = (test_pred >= 0.5).astype(int)

        train_metric = f1_score(y_train, train_pred, average="micro", zero_division=0)
        test_metric = f1_score(y_test, test_pred, average="micro", zero_division=0)
        metric_name = "F1"

    else:
        unique_target_values = target.nunique(dropna=True)
        if unique_target_values < 2:
            raise ValueError("Target must contain at least two unique values.")

        is_classification = (
            is_bool_dtype(target)
            or not is_numeric_dtype(target)
            or unique_target_values <= classification_unique_threshold
        )

        if is_classification:
            task_type = "binary_classification" if unique_target_values == 2 else "multiclass_classification"
            stratify = target if target.value_counts().min() >= 2 else None

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                target,
                test_size=test_size,
                random_state=random_seed,
                stratify=stratify,
            )

            model = CatBoostClassifier(
                loss_function="Logloss" if unique_target_values == 2 else "MultiClass",
                verbose=False,
                allow_writing_files=False,
                random_seed=random_seed,
            )
            model.fit(X_train, y_train, cat_features=cat_features)

            train_pred = np.asarray(model.predict(X_train)).reshape(-1)
            test_pred = np.asarray(model.predict(X_test)).reshape(-1)

            train_metric = f1_score(y_train, train_pred, average="weighted", zero_division=0)
            test_metric = f1_score(y_test, test_pred, average="weighted", zero_division=0)
            metric_name = "F1"

        else:
            task_type = "regression"

            X_train, X_test, y_train, y_test = train_test_split(
                X, target, test_size=test_size, random_state=random_seed
            )

            model = CatBoostRegressor(
                verbose=False,
                allow_writing_files=False,
                random_seed=random_seed,
            )
            model.fit(X_train, y_train, cat_features=cat_features)

            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)

            train_metric = mean_absolute_error(y_train, train_pred)
            test_metric = mean_absolute_error(y_test, test_pred)
            metric_name = "MAE"

    return {
        "model": model,
        "features": model.feature_names_,
        "task_type": task_type,
        "metric_name": metric_name,
        "train_metric": train_metric,
        "test_metric": test_metric,
    }


def original_data_training_pipeline(df_path, y, path_to_save):
    """
    The function recieves a path to a pandas dataframe and a regressed variable name

    Than the following pipeline is executed:
    1. The function selects numerical and categorical features from the dataframe
    2. The function fits a catboost model
    3. The CatBoost model is saved to `path_to_save`
    """
    # reading the dataset
    df = pd.read_csv(df_path)

    # feature selection
    features = detect_feature_types(df)

    numerical_features = features['numerical_features']
    categorical_features = features['categorical_features']

    # preparing the dataset
    df = prepare_df(df, categorical_features, numerical_features)

    # splitting the data into train/test

    train_dataset, test_dataset = train_test_split(
            df, test_size=0.1, random_state=2114
        )
    
    if len(test_dataset) > 10000:
        test_dataset = test_dataset[-10000:]

    path_train = path_to_save + 'train_part.csv'
    path_anomaly = path_to_save + 'anomaly_part.csv'

    train_dataset.to_csv(path_train)
    test_dataset.to_csv(path_anomaly)

    # training the model
    training_result = fit_catboost_auto(
        train_dataset,
        numerical_features,
        categorical_features,
        y,
        classification_unique_threshold=25,
    )

    model = training_result["model"]
    base_path = Path(path_to_save)
    model_path = base_path.with_suffix(".cbm")
    metadata_path = base_path.with_suffix(".json")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(str(model_path))

    metadata = {
        "df_path": str(df_path),
        "train_path": path_train,
        "anomaly_path": path_anomaly,
        "target_column": y,
        "model_path": str(model_path),
        "task_type": training_result["task_type"],
        "metric_name": training_result["metric_name"],
        "train_metric": float(training_result["train_metric"]),
        "test_metric": float(training_result["test_metric"]),
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        **training_result,
        "df_path": str(df_path),
        "target_column": y,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
    }


# additional functions
def prepare_df(
    df: pd.DataFrame,
    categorical_columns: list[str],
    numerical_columns: list[str],
    ) -> pd.DataFrame:

    # print(numerical_columns)
    
    df = df.copy()

    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna("NAN")
            df[col] = df[col].replace([np.inf, -np.inf], "NAN")
            df[col] = df[col].astype('str')
            
    for col in numerical_columns:
        if col in df.columns:
            df[col] = df[col].clip(lower=-(10**100), upper=10**100)
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-999999)

    return df
