"""Titanic Survival Predictor - Minor Project (Data Science)
Author: Harshit Kumar Singh
Run from this folder:  python titanic_survival_predictor.py
"""
import matplotlib
matplotlib.use("Agg")                     # save graphs to files
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def save(name):
    """Save the current graph into the outputs folder."""
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close()

# 1. Load data
df = pd.read_csv("data/titanic.csv")
print("Shape:", df.shape)
print("Missing values:\n", df.isnull().sum()[lambda s: s > 0])

# 2. Exploratory data analysis
sns.countplot(data=df, x="Survived"); plt.title("Survival count (0 = No, 1 = Yes)"); save("1_survival_count")
for i, col in enumerate(["Sex", "Pclass"], start=2):
    sns.barplot(data=df, x=col, y="Survived", errorbar=None)
    plt.title(f"Survival rate by {col}"); save(f"{i}_survival_by_{col.lower()}")
    print(df.groupby(col)["Survived"].mean().round(3))
sns.histplot(data=df, x="Age", hue="Survived", bins=30, multiple="stack"); plt.title("Age and survival"); save("4_age")

# 3. Feature engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
numeric = ["Age", "Fare", "FamilySize"]
categorical = ["Pclass", "Sex", "Embarked"]
X, y = df[numeric + categorical], df["Survived"]

# 4. Train/test split (80/20, same class ratio in both)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Cleaning + model in one pipeline, so test data never influences the cleaning
prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

# 6. Evaluate
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
cv = cross_val_score(model, X_train, y_train, cv=5)
metrics = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
           "Recall": recall_score(y_test, pred), "F1 score": f1_score(y_test, pred),
           "ROC AUC": roc_auc_score(y_test, prob), "5-fold CV accuracy (train)": cv.mean()}
pd.Series(metrics, name="Value").round(3).to_csv("outputs/metrics.csv", index_label="Metric")
print(pd.Series(metrics).round(3))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues"); plt.title("Confusion matrix"); save("5_confusion_matrix")
RocCurveDisplay.from_predictions(y_test, prob); plt.title("ROC curve"); save("6_roc_curve")

# 7. Example prediction
sample = pd.DataFrame([{"Age": 20, "Fare": 30, "FamilySize": 1, "Pclass": 2, "Sex": "female", "Embarked": "S"}])
print("Sample passenger survival probability:", round(model.predict_proba(sample)[0, 1], 3))
