##1. Install & Import Libraries


# Install required libraries (if needed)
!pip -q install xgboost

# Imports
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

import xgboost as xgb

##2. Load Dataset

# Upload files manually in Colab
from google.colab import files
uploaded = files.upload()

# Load datasets
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Preview
train.head()

##3. Target Variable Preparation

target = "Churn"
id_col = "id"

# Convert Yes/No → 1/0
train[target] = train[target].map({"Yes": 1, "No": 0}).astype(int)

# Check
print(train[target].unique())

##4. Basic Data Preprocessing

# Select categorical columns EXCLUDING target
cat_cols = train.select_dtypes(include=['object']).columns.tolist()

# Encode consistently across train & test
for col in cat_cols:
    le = LabelEncoder()

    train[col] = train[col].astype(str)
    test[col] = test[col].astype(str)

    le.fit(pd.concat([train[col], test[col]]))

    train[col] = le.transform(train[col])
    test[col] = le.transform(test[col])

##5. Feature & Target Split

X = train.drop([target, id_col], axis=1)
y = train[target]

X_test = test.drop([id_col], axis=1)

##6. Train-Validation Split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

##7. Model Training (XGBoost – Best for AUC)

model = xgb.XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='auc',
    random_state=42
)

model.fit(X_train, y_train)

##8. Validation (ROC-AUC Score)

y_pred_proba = model.predict_proba(X_val)[:, 1]

auc = roc_auc_score(y_val, y_pred_proba)
print("Validation ROC-AUC:", auc)

##9. Train on Full Data

model.fit(X, y)

##10. Predict on Test Data

test_pred_proba = model.predict_proba(X_test)[:, 1]

##11. Create Submission File

submission = pd.DataFrame({
    "id": test[id_col],
    "Churn": test_pred_proba
})

submission.to_csv("submission.csv", index=False)

submission.head()

##12. Download Submission

files.download("submission.csv")
