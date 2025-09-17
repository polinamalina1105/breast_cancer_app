from sklearn.datasets import fetch_openml
import pandas as pd
import time
from sklearn.datasets import fetch_openml
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.datasets import load_breast_cancer

breast_cancer = load_breast_cancer()
df = pd.DataFrame(data=breast_cancer.data, columns=breast_cancer.feature_names)

df.dropna(inplace=True)

df.dropna(inplace=True)

df["target"] = breast_cancer.target
X = df.drop("target", axis=1)
y = df["target"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train = np.array(X_train)
y_train = np.array(y_train)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import KFold, StratifiedKFold, LeaveOneOut, cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
import joblib

param_grid = {
    "C": [0.001, 0.01, 0.05, 0.1, 1, 10, 100, 1000],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],
}
grid_search = GridSearchCV(
    estimator=LogisticRegression(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    error_score="raise",
)
grid_search.fit(X_train, y_train)
print(
    "Лучшее значение при использовании наилучших параметров, найденных с помощью grid search:",
    grid_search.best_score_,
)

param_grid = {
    "min_samples_split": [0.1, 1.0, 10, 100, 1000],
    "max_depth": [1, 10, 100, 1000],
    "splitter": ["best", "random"],
    "min_weight_fraction_leaf": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
}
grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)
print(
    "Лучшее значение при использовании наилучших параметров, найденных с помощью grid search:",
    grid_search.best_score_,
)

param_grid = {
    "min_samples_split": [0.1, 1.0, 10, 100, 1000],
    "max_depth": [1, 10, 100, 1000],
    "min_weight_fraction_leaf": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
}
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)
print(
    "Лучшее значение при использовании наилучших параметров, найденных с помощью grid search:",
    grid_search.best_score_,
)

param_grid = {"weights": ["uniform", "distance"]}
grid_search = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=1,
)
grid_search.fit(X_train, y_train)
print(
    "Лучшее значение при использовании наилучших параметров, найденных с помощью grid search:",
    grid_search.best_score_,
)

model1 = SVC(probability=True, random_state=42)
cv_results = cross_val_score(model1, X, y, cv=skf, scoring="accuracy", n_jobs=-1)

print("Среднее по кросс-валидации:", cv_results.mean())

param_grid = {
    "learning_rate": [0.0, 0.1, 1.0, 10.0, 100.0],
    "loss": ["log_loss", "exponential"],
    "subsample": [0.1, 0.25, 0.5, 0.75, 1.0],
    "min_samples_split": [0.1, 1.0, 10, 100, 1000],
}
grid_search = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=1,
)
grid_search.fit(X_train, y_train)
print(
    "Лучшее значение при использовании наилучших параметров, найденных с помощью grid search:",
    grid_search.best_score_,
)

import os

# Создаём папку, если её нет
os.makedirs("model", exist_ok=True)

joblib.dump(grid_search.best_estimator_, "model/model.pkl")

"""Лучшая модель - градиентный бустинг"""