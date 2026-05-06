# Fraud Detection ML Model

## Overview
This project implements a machine learning pipeline for fraud detection using synthetic data. It demonstrates handling imbalanced datasets (common in fraud detection) using SMOTE oversampling and trains a Random Forest classifier.

## Features
- Synthetic dataset generation with realistic class imbalance (99% non-fraud, 1% fraud)
- Data preprocessing with SMOTE for class balancing
- Random Forest model training and evaluation
- Comprehensive evaluation metrics (precision, recall, F1-score)
- Model serialization for deployment

## Requirements
- Python 3.11+
- pandas >= 2.0
- numpy >= 1.24
- scikit-learn >= 1.3
- imbalanced-learn >= 0.11

## Installation

1. **Clone or download** the repository to your local machine.

2. **Set up virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn
   ```

## Usage

### Running the Model
1. Navigate to the project directory.
2. Activate the virtual environment (if using one).
3. Run the script:
   ```bash
   python fraud_detection.py
   ```

### Expected Output
The script will:
- Generate and display dataset statistics
- Show class distribution before and after SMOTE
- Train the model and display training progress
- Output confusion matrix and classification report
- Save the trained model as `fraud_detection_model.pkl`

### Sample Results
```
Dataset shape: (10000, 21)
Class distribution:
is_fraud
0    9859
1     141

After SMOTE - Training class distribution:
0    7887
1    7887

Confusion Matrix:
[[1970    2]
 [  23    5]]

Classification Report:
              precision    recall  f1-score   support
           0       0.99      1.00      0.99      1972
           1       0.71      0.18      0.29        28

Model saved as 'fraud_detection_model.pkl'
```

## Code Structure
- `fraud_detection.py`: Main script containing data generation, preprocessing, training, and evaluation
- `fraud_detection_model.pkl`: Serialized trained model (generated after running)

## Customization
- **Dataset**: Modify `make_classification` parameters in the script to change dataset characteristics
- **Model**: Experiment with different classifiers or hyperparameters
- **Evaluation**: Add additional metrics or cross-validation as needed

## Notes
- This uses synthetic data for demonstration. For real-world use, replace with actual fraud datasets (e.g., from Kaggle)
- Fraud detection often requires domain expertise and careful feature engineering
- Model performance may vary with different data distributions

## License
This project is for educational purposes. Use appropriate licenses for production use.