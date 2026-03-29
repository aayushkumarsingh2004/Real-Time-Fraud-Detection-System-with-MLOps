import pandas as pd
import mlflow
import mlflow.xgboost
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from sklearn.metrics import classification_report, f1_score

# Load the dataset
print("Loading dataset...")
df = pd.read_csv("data/creditcard.csv")

# Print the size of the dataset (rows, columns)
print(f"Dataset loaded successfully! It has {df.shape[0]} rows and {df.shape[1]} columns.")

# Check how many transactions are normal vs. fraud
print("\n--- Checking for Imbalance ---")
class_counts = df['Class'].value_counts()
print(f"Normal Transactions (0): {class_counts[0]}")
print(f"Fraud Transactions (1): {class_counts[1]}")

# Separate the 'Features' (X) from the 'Answer Key' (y)
print("\n--- Preparing Data for Training ---")
X = df.drop('Class', axis=1)  # X contains all columns EXCEPT 'Class'
y = df['Class']               # y contains ONLY the 'Class' column

# Split the data (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training data size: {X_train.shape[0]} transactions")
print(f"Testing data size: {X_test.shape[0]} transactions")

# Apply SMOTE only to the Training Data
print("\n--- Applying SMOTE to balance the Training Data ---")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Check the new balance
print("Before SMOTE, training fraud cases:", sum(y_train == 1))
print("After SMOTE, training fraud cases:", sum(y_train_smote == 1))
print("After SMOTE, training normal cases:", sum(y_train_smote == 0))

# --- Step 10: Training with MLflow Tracking ---
print("\n--- Starting MLflow Experiment ---")

# Give our diary a name
mlflow.set_experiment("Fraud_Detection_Experiment")

# Start recording!
with mlflow.start_run():
    
    # These are our "dials" (Hyperparameters). We removed the restrictions!
    params = {
        "random_state": 42,
        "n_estimators": 100      # How many trees to build
    }
    
    # Tell MLflow to write down our dial settings
    mlflow.log_params(params)

    print("Training the XGBoost Model (This might take a minute)...")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train_smote, y_train_smote)
    
    print("Taking the Final Exam...")
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    
    # Tell MLflow to write down our final grade
    mlflow.log_metric("f1_score", f1)
    
    # Safely save the model file inside our MLflow diary
    mlflow.xgboost.log_model(model, "xgboost_model")
    
    print(f"\nFinal F1-Score: {f1 * 100:.2f}%")
    print("Experiment securely tracked in MLflow!")