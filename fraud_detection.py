"""
Fraud Detection ML Model

This script implements a machine learning pipeline for fraud detection:
- Generates synthetic imbalanced dataset
- Applies SMOTE for class balancing
- Trains a Random Forest classifier
- Evaluates performance and saves the model
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib


# Configuration constants
RANDOM_STATE = 42
N_SAMPLES = 10000
N_FEATURES = 20
N_INFORMATIVE = 15
N_REDUNDANT = 5
TEST_SIZE = 0.2
CLASS_WEIGHTS = [0.99, 0.01]  # 99% non-fraud, 1% fraud
N_ESTIMATORS = 100
MODEL_FILENAME = 'fraud_detection_model.pkl'


def generate_fraud_dataset():
    """Generate synthetic fraud detection dataset with class imbalance."""
    X, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=N_INFORMATIVE,
        n_redundant=N_REDUNDANT,
        n_classes=2,
        weights=CLASS_WEIGHTS,
        random_state=RANDOM_STATE
    )
    return X, y


def create_dataframe(X, y):
    """Convert numpy arrays to pandas DataFrame for easier handling."""
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(N_FEATURES)])
    df['is_fraud'] = y
    return df


def preprocess_data(X, y):
    """Split data and apply SMOTE for class balancing."""
    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Apply SMOTE to balance classes
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    return X_train_balanced, X_test, y_train_balanced, y_test


def train_model(X_train, y_train):
    """Train Random Forest classifier."""
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance and print results."""
    y_pred = model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


def save_model(model, filename=MODEL_FILENAME):
    """Save trained model to disk."""
    joblib.dump(model, filename)
    print(f"\nModel saved as '{filename}'")


def main():
    """Main execution function."""
    print("Fraud Detection ML Pipeline")
    print("=" * 40)

    # Generate dataset
    print("Generating synthetic dataset...")
    X, y = generate_fraud_dataset()
    df = create_dataframe(X, y)

    print(f"Dataset shape: {df.shape}")
    print("Class distribution:")
    print(df['is_fraud'].value_counts())

    # Preprocess data
    print("\nPreprocessing data with SMOTE...")
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    print("After SMOTE - Training class distribution:")
    print(pd.Series(y_train).value_counts())

    # Train model
    print("\nTraining Random Forest model...")
    model = train_model(X_train, y_train)

    # Evaluate model
    print("Evaluating model performance...")
    evaluate_model(model, X_test, y_test)

    # Save model
    save_model(model)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()