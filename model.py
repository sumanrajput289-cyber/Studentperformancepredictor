# =====================================================================
# STUDENT PERFORMANCE PREDICTOR - MACHINE LEARNING TRAINING MODULE
# BCA FINAL YEAR PROJECT - ACADEMIC CODE
# =====================================================================
# Description: This script loads the student performance dataset, 
#              performs categorical variable mapping using individual 
#              LabelEncoders, splits the data, trains a Random Forest 
#              Classifier, evaluates model performance, and saves both 
#              the trained model and its encoders for Flask deployment.
# =====================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------------------
print("========================================= ")
print("STEP 1: LOADING DATASET                   ")
print("========================================= ")

# Load the CSV dataset provided for student performance
csv_path = "Indian_Student_Performance_Dataset_500.csv"
try:
    df = pd.read_csv(csv_path)
    print(f"Dataset Loaded Successfully from: '{csv_path}'")
    print(f"Dataset Dimensions: {df.shape[0]} rows, {df.shape[1]} columns\n")
except FileNotFoundError:
    print(f"Error: The file '{csv_path}' was not found in the workspace.")
    exit(1)

# Display sample records from the dataset
print("First 5 rows of the dataset:")
print(df.head())
print("-" * 70)

# ---------------------------------------------------------------------
# 2. DATA PREPROCESSING & CATEGORICAL ENCODING
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 2: PREPROCESSING DATA                ")
print("========================================= ")

# Drop 'Student_ID' as it is a unique identifier and does not contribute to prediction
if 'Student_ID' in df.columns:
    df.drop("Student_ID", axis=1, inplace=True)
    print("Dropped unnecessary identifier feature: 'Student_ID'\n")

# Define columns that require encoding
categorical_features = [
    'Gender',
    'City',
    'State',
    'Internet_Access',
    'Extracurricular_Participation'
]
target_column = 'Final_Performance'

# We use a dictionary of separate LabelEncoders rather than a single instance
# to avoid overwriting classes between different categorical columns.
label_encoders = {}

print("Fitting Label Encoders for Categorical Features:")
for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f" - Encoded '{col}': {list(le.classes_)} -> {list(range(len(le.classes_)))}")

# Encode the target variable separately
target_encoder = LabelEncoder()
df[target_column] = target_encoder.fit_transform(df[target_column])
label_encoders[target_column] = target_encoder
print(f" - Encoded Target '{target_column}': {list(target_encoder.classes_)} -> {list(range(len(target_encoder.classes_)))}")
print("-" * 70)

# ---------------------------------------------------------------------
# 3. SPLIT DATASET INTO FEATURES (X) AND TARGET (y)
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 3: TRAIN-TEST SPLIT                  ")
print("========================================= ")

X = df.drop(target_column, axis=1)
y = df[target_column]

# Perform an 80/20 train/test split to evaluate generalization performance
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.20, 
    random_state=42, 
    stratify=y
)

print(f"Training dataset size: {X_train.shape[0]} records")
print(f"Testing dataset size: {X_test.shape[0]} records")
print("-" * 70)

# ---------------------------------------------------------------------
# 4. MODEL CREATION & TRAINING
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 4: MODEL TRAINING                    ")
print("========================================= ")

# Instantiate the Random Forest Classifier with balanced class weights
# We set random_state=42 for reproducibility of the analysis results
print("Initializing Random Forest Classifier with 200 estimators (balanced)...")
model = RandomForestClassifier(
    n_estimators=200, 
    random_state=42,
    class_weight='balanced'
)

# Train the classifier using the training partition
model.fit(X_train, y_train)
print("Model Training Completed successfully.")
print("-" * 70)

# ---------------------------------------------------------------------
# 5. MODEL EVALUATION
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 5: MODEL EVALUATION                  ")
print("========================================= ")

# Predict on the test partition
y_pred = model.predict(X_test)

# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"Overall Testing Accuracy: {round(accuracy * 100, 2)}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("-" * 70)

# ---------------------------------------------------------------------
# 6. FEATURE IMPORTANCE ANALYSIS
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 6: FEATURE IMPORTANCE ANALYSIS       ")
print("========================================= ")

# Analyze feature weights to gain academic insights
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance_Score': model.feature_importances_
}).sort_values(by='Importance_Score', ascending=False)

print("Ranked Importance of Student Performance Predictors:")
print(importance_df.to_string(index=False))
print("-" * 70)

# ---------------------------------------------------------------------
# 7. MODEL SERIALIZATION
# ---------------------------------------------------------------------
print("\n========================================= ")
print("STEP 7: DUMP MODEL & ENCODERS             ")
print("========================================= ")

# We pack the model and the label encoders into a single dictionary object 
# so the web service can easily preprocess user input and make predictions.
model_save_path = "student_performance_model.pkl"
payload = {
    'model': model,
    'encoders': label_encoders
}

joblib.dump(payload, model_save_path)
print(f"Model and Encoder payload successfully serialized to: '{model_save_path}'")
print("========================================= ")
