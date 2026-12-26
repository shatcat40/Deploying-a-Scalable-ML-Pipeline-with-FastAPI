import os

import pandas as pd

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)
# Determine the project directory and load the Census dataset
project_path = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(project_path, "data", "census.csv")

print(f"Loading dataset from: {data_path}")

data = pd.read_csv(data_path)

print(f"Dataset loaded successfully: {data.shape}")

# Split the dataset while preserving salary class proportions
train, test = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["salary"]
)

print(f"Training dataset shape: {train.shape}")
print(f"Testing dataset shape: {test.shape}")

print("\nTraining class distribution:")
print(train["salary"].value_counts(normalize=True) * 100)

print("\nTesting class distribution:")
print(test["salary"].value_counts(normalize=True) * 100)

# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Preprocess training data and fit encoders
X_train, y_train, encoder, lb = process_data(
    train,
    categorical_features=cat_features,
    label="salary",
    training=True
)

X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

# Inspect processed dataset dimensions
print("\nProcessed dataset dimensions:")
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# Inspect encoded target classes
print(f"\nTarget classes: {lb.classes_}")

# Inspect one-hot encoded features
encoded_features = encoder.get_feature_names_out(cat_features)

print(f"\nNumber of encoded features: {len(encoded_features)}")
print(f"First 15 encoded features:\n{encoded_features[:15]}")


# Train the Random Forest Classifier
print("\nTraining Random Forest Classifier...")

model = train_model(X_train, y_train)

print("Model training completed successfully.")
print(f"Number of decision trees: {len(model.estimators_)}")
print(f"Number of input features: {model.n_features_in_}")

# Define the model artifact directory
model_dir = os.path.join(project_path, "model")
os.makedirs(model_dir, exist_ok=True)

# Define artifact file paths
model_path = os.path.join(model_dir, "model.pkl")
encoder_path = os.path.join(model_dir, "encoder.pkl")
lb_path = os.path.join(model_dir, "lb.pkl")

# Save the trained model and fitted encoders
save_model(model, model_path)
save_model(encoder, encoder_path)
save_model(lb, lb_path)

print(f"\nModel saved to: {model_path}")
print(f"Encoder saved to: {encoder_path}")
print(f"Label binarizer saved to: {lb_path}")

# Reload saved machine learning artifacts
model = load_model(model_path)
encoder = load_model(encoder_path)
lb = load_model(lb_path)

print("\nAll machine learning artifacts loaded successfully.")


# Generate predictions using the restored model
print("\nGenerating predictions on testing data...")

preds = inference(model, X_test)

print(f"Total predictions: {len(preds)}")
print(f"First 10 predictions: {preds[:10]}")
print(f"First 10 actual labels: {y_test[:10]}")

# Calculate model performance metrics
p, r, fb = compute_model_metrics(y_test, preds)
accuracy = accuracy_score(y_test, preds)

# Calculate majority-class baseline
baseline = (y_test == 0).mean()

# Display model performance
print("\nModel Performance")
print("---------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {p:.4f}")
print(f"Recall:    {r:.4f}")
print(f"F1 Score:  {fb:.4f}")

# Compare against the majority-class baseline
print(f"\nBaseline accuracy: {baseline:.4f}")
print(f"Improvement: {(accuracy - baseline) * 100:.2f} percentage points")

# Generate confusion matrix
cm = confusion_matrix(y_test, preds, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix")
print(cm)

print(f"\nTrue Negatives:  {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives:  {tp}")


# Evaluate model performance across categorical slices
print("\nEvaluating categorical data slices...")

slice_path = os.path.join(project_path, "slice_output.txt")

with open(slice_path, "w", encoding="utf-8") as f:
    for col in cat_features:
        for slicevalue in sorted(test[col].unique()):
            count = test[test[col] == slicevalue].shape[0]

            p, r, fb = performance_on_categorical_slice(
                data=test,
                column_name=col,
                slice_value=slicevalue,
                categorical_features=cat_features,
                label="salary",
                encoder=encoder,
                lb=lb,
                model=model
            )

            print(f"{col}: {slicevalue}, Count: {count:,}", file=f)
            print(
                f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}",
                file=f
            )
            print(file=f)

print(f"Slice performance saved to: {slice_path}")
print("\nMachine learning pipeline completed successfully.")
