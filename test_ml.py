import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


@pytest.fixture
def sample_data():
    """Create a small sample dataset for unit testing."""
    return pd.DataFrame({
        "age": [25, 35, 45, 55],
        "education": [
            "HS-grad",
            "Bachelors",
            "Masters",
            "HS-grad"
        ],
        "hours-per-week": [40, 45, 50, 35],
        "salary": ["<=50K", ">50K", ">50K", "<=50K"]
    })


@pytest.fixture
def processed_data(sample_data):
    """Prepare sample features and labels for model testing."""
    X, y, _, _ = process_data(
        sample_data,
        categorical_features=["education"],
        label="salary",
        training=True
    )

    return X, y


@pytest.fixture
def trained_model(processed_data):
    """Train a Random Forest using the sample dataset."""
    X_train, y_train = processed_data

    return train_model(X_train, y_train)


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ([0], "<=50K"),
        ([1], ">50K"),
    ]
)
def test_apply_label(prediction, expected):
    """Verify binary predictions convert to correct salary labels."""
    result = apply_label(prediction)

    assert result == expected


def test_process_data(sample_data):
    """Verify categorical encoding and binary label conversion."""
    X, y, encoder, lb = process_data(
        sample_data,
        categorical_features=["education"],
        label="salary",
        training=True
    )

    assert X.shape == (4, 5)
    assert y.shape == (4,)
    assert y.tolist() == [0, 1, 1, 0]
    assert len(encoder.categories_[0]) == 3
    assert lb.classes_.tolist() == ["<=50K", ">50K"]


def test_train_model(processed_data):
    """Verify model training returns a fitted Random Forest."""
    X_train, y_train = processed_data

    model = train_model(X_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    check_is_fitted(model)
    assert model.n_features_in_ == X_train.shape[1]
    assert len(model.estimators_) == 100


def test_inference(trained_model, processed_data):
    """Verify inference returns valid binary predictions."""
    X, _ = processed_data

    predictions = inference(trained_model, X)

    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (X.shape[0],)
    assert set(predictions).issubset({0, 1})

    np.testing.assert_array_equal(
        predictions,
        trained_model.predict(X)
    )


def test_compute_model_metrics():
    """Verify precision, recall, and F1 against known results."""
    y_true = np.array([0] * 150 + [1] * 50)

    y_pred = np.array(
        [0] * 130 + [1] * 20 +
        [0] * 10 + [1] * 40
    )

    precision, recall, f1 = compute_model_metrics(y_true, y_pred)

    assert precision == pytest.approx(40 / 60)
    assert recall == pytest.approx(40 / 50)
    assert f1 == pytest.approx(80 / 110)


def test_save_load_model(trained_model, processed_data, tmp_path):
    """Verify serialization preserves model predictions."""
    X, _ = processed_data

    model_path = tmp_path / "test_model.pkl"

    original_predictions = inference(trained_model, X)

    save_model(trained_model, model_path)

    assert model_path.is_file()

    loaded_model = load_model(model_path)

    assert isinstance(loaded_model, RandomForestClassifier)
    check_is_fitted(loaded_model)

    loaded_predictions = inference(loaded_model, X)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions
    )
