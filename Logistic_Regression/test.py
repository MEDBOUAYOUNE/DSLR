from logreg_train import Logistic_Regression
from Helpers.load_dataset import load_dataset
import numpy as np


df = load_dataset("../DATA/dataset_train.csv")
df = df.dropna(subset=["Hogwarts House"])

features = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])
target = df['Hogwarts House']


# SGD _test

model = Logistic_Regression()
X = model.normalized_X(np.asarray(features, dtype=float))  # standardize, NaN -> 0
y = (np.asarray(target) == "Gryffindor").astype(float)     # binary labels (one-vs-all)

weights = np.zeros(features.shape[1])
bias = 0.0
lr = 0.01

_iter = 1000
for _ in range(_iter):
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    for i in range(len(X)):
        _pred = bias + X[i] @ weights                # prediction
        _zeta = 1 / (1 + np.exp(-_pred))             # sigmoid func
        _error = _zeta - y[i]
        weights -= lr * _error * X[i]                # update weights
        bias -= lr * _error                          # update bias

acc = np.mean(((1 / (1 + np.exp(-(bias + X @ weights)))) >= 0.5) == y)
print(f"accuracy (Gryffindor vs rest): {acc:.4f}")
