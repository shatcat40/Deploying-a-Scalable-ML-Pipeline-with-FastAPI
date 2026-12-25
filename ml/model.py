import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data
# TODO: add necessary import


# Optional: implement hyperparameter tuning.
def train_model(X_train, y_train):
    """
    Trains and returns a Random Forest classification model.

    Parameters
    ----------
    X_train : np.array
        Processed training features.
    y_train : np.array
        Binary training labels.

    Returns
    -------
    model : RandomForestClassifier
        Trained Random Forest classification model.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and F1.

    Inputs
    ------
    y : np.array
        Known labels, binarized.
    preds : np.array
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """
    Run model inference and return predictions.

    Parameters
    ----------
    model : RandomForestClassifier
        Trained classification model.
    X : np.array
        Processed features used for prediction.

    Returns
    -------
    preds : np.array
        Predicted binary salary classifications.
    """
    preds = model.predict(X)

    return preds


def save_model(model, path):
    """
    Serialize a machine learning artifact to a pickle file.

    Parameters
    ----------
    model : object
        Trained model or fitted encoder.
    path : str
        Destination path for the pickle file.
    """
    with open(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """
    Deserialize a machine learning artifact from a pickle file.

    Parameters
    ----------
    path : str
        Path to the saved pickle file.

    Returns
    -------
    model : object
        Restored machine learning model or fitted encoder.
    """
    with open(path, "rb") as file:
        model = pickle.load(file)

    return model


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label, encoder, lb, model
):
    """
    Compute classification metrics for a categorical data slice.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing features and labels.
    column_name : str
        Categorical column used to select the slice.
    slice_value : str
        Specific category to evaluate.
    categorical_features : list
        Names of categorical features.
    label : str
        Target column name.
    encoder : OneHotEncoder
        Fitted categorical feature encoder.
    lb : LabelBinarizer
        Fitted label binarizer.
    model : RandomForestClassifier
        Trained classification model.

    Returns
    -------
    precision : float
        Precision for the selected slice.
    recall : float
        Recall for the selected slice.
    fbeta : float
        F1 score for the selected slice.
    """
    slice_data = data[data[column_name] == slice_value]

    if slice_data.empty:
        raise ValueError(
            f"No data found for {column_name} = {slice_value}"
        )

    X_slice, y_slice, _, _ = process_data(
        slice_data,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb
    )

    preds = inference(model, X_slice)

    precision, recall, fbeta = compute_model_metrics(y_slice, preds)

    return precision, recall, fbeta
