import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, mean_absolute_error, root_mean_squared_error, r2_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

BASE_DIR = r"C:\Users\ARDA\.gemini\antigravity\scratch\operasyonel_yz_odev\data"

datasets = [
    ("O01_Restoran_Bahsis.csv", "high_tip", "classification"),
    ("O02_Firma_Yatirim_Tutari.csv", "invest", "regression"),
    ("O03_Okul_Basari.csv", "high_achievement", "classification"),
]

for fname, target, ptype in datasets:
    print("=" * 80)
    print(f"DATASET: {fname} | TARGET: {target} | TYPE: {ptype}")
    df = pd.read_csv(os.path.join(BASE_DIR, fname))
    print(f"Shape: {df.shape}")
    print("Dtypes:\n", df.dtypes)
    print("Missing:\n", df.isnull().sum())
    print("Duplicates:", df.duplicated().sum())
    print("\nDescribe:\n", df.describe(include="all"))

    if ptype == "classification":
        print("\nTarget distribution:\n", df[target].value_counts())
        print("Target ratio:\n", df[target].value_counts(normalize=True).round(4))
    else:
        print("\nTarget skewness:", df[target].skew().round(4))
        print("\nCorrelations:\n", df.corr(numeric_only=True))

    X = df.drop(columns=[target])
    y = df[target]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor_scaled = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ])
    preprocessor_tree = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ])

    if ptype == "classification":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        models = {
            "LogisticRegression": Pipeline([("prep", preprocessor_scaled), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
            "KNN": Pipeline([("prep", preprocessor_scaled), ("clf", KNeighborsClassifier(n_neighbors=5))]),
            "SVC": Pipeline([("prep", preprocessor_scaled), ("clf", SVC(probability=True, random_state=42))]),
            "DecisionTree": Pipeline([("prep", preprocessor_tree), ("clf", DecisionTreeClassifier(max_depth=5, random_state=42))]),
            "RandomForest": Pipeline([("prep", preprocessor_tree), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))]),
            "GradientBoosting": Pipeline([("prep", preprocessor_tree), ("clf", GradientBoostingClassifier(random_state=42))]),
        }
        print("\n--- Classification Results (80/20 stratified, random_state=42) ---")
        for name, pipe in models.items():
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)[:, 1]
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            auc = roc_auc_score(y_test, probs)
            print(f"{name:18s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        models = {
            "LinearRegression": Pipeline([("prep", preprocessor_scaled), ("reg", LinearRegression())]),
            "Ridge": Pipeline([("prep", preprocessor_scaled), ("reg", Ridge(alpha=1.0))]),
            "SVR_rbf": Pipeline([("prep", preprocessor_scaled), ("reg", SVR(kernel="rbf", C=100))]),
            "KNN_reg": Pipeline([("prep", preprocessor_scaled), ("reg", KNeighborsRegressor(n_neighbors=5))]),
            "DecisionTreeReg": Pipeline([("prep", preprocessor_tree), ("reg", DecisionTreeRegressor(max_depth=5, random_state=42))]),
            "RandomForestReg": Pipeline([("prep", preprocessor_tree), ("reg", RandomForestRegressor(n_estimators=200, random_state=42))]),
            "GradientBoostingReg": Pipeline([("prep", preprocessor_tree), ("reg", GradientBoostingRegressor(random_state=42))]),
        }
        print("\n--- Regression Results (80/20, random_state=42) ---")
        for name, pipe in models.items():
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            rmse = root_mean_squared_error(y_test, preds)
            r2 = r2_score(y_test, preds)
            print(f"{name:20s} | MAE: {mae:8.4f} | RMSE: {rmse:8.4f} | R2: {r2:7.4f}")
