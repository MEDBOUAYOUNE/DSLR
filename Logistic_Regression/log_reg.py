import json
import numpy as np
import pandas as pd

class Logistic_Regression:
    """ Logistic Rgression (Same behivour of LR in SkLearn without Regularization) """

    def __init__(self, lr: float =0.1,
            iterations: int = 1000):
        """Initialize the model hyper-parameters.

        Args:
            lr: Learning rate used by gradient descent.
            iterations: Number of gradient descent iterations.
        """
        self.lr = lr
        self.iterations = iterations

    def Calc_prediction(self, intercept: float,
            slope: np.ndarray,
            X: np.ndarray) -> np.ndarray:
        """Compute the linear score z = intercept + X . slope.

        Args:
            intercept: Bias term.
            slope: Weights vector of shape (n_features,).
            X: Samples matrix of shape (n_samples, n_features).

        Returns:
            Array of shape (n_samples,) with the raw linear scores.
        """
        return intercept + X @ slope

    def Calc_sgmoid(self, intercept: float,
            slope: np.ndarray,
            X: np.ndarray) ->np.ndarray:
        """Compute the sigmoid of the linear score: 1 / (1 + e^-z).

        Args:
            intercept: Bias term.
            slope: Weights vector of shape (n_features,).
            X: Samples matrix of shape (n_samples, n_features).

        Returns:
            Array of shape (n_samples,) with probabilities in (0, 1).
        """
        z = self.Calc_prediction(intercept, slope, X)
        return 1 / (1 + np.exp(-z))

    def Calc_errors(self,
            intercept: float,
            slope: np.ndarray,
            X: np.ndarray,
            y: np.ndarray) ->float:
        """Compute the mean binary cross-entropy (log loss).

        loss = -mean(y * log(p) + (1 - y) * log(1 - p))

        Args:
            intercept: Bias term.
            slope: Weights vector of shape (n_features,).
            X: Samples matrix of shape (n_samples, n_features).
            y: True binary labels (0 or 1) of shape (n_samples,).

        Returns:
            The average log loss over all samples.
        """
        eps = 1e-15
        _pred = np.clip(self.Calc_sgmoid(intercept, slope, X), eps, 1 - eps)
        return -np.mean((y * np.log(_pred)) + ((1 - y) * np.log(1 - _pred)))
    
    def Calc_gradients(self,
            intercept: float,
            slope: np.ndarray,
            X: np.ndarray,
            y: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute the log loss gradients w.r.t. weights and intercept.

        dW = X^T (p - y) / n      db = mean(p - y)

        Args:
            intercept: Bias term.
            slope: Weights vector of shape (n_features,).
            X: Samples matrix of shape (n_samples, n_features).
            y: True binary labels (0 or 1) of shape (n_samples,).

        Returns:
            Tuple (gradient of slope with shape (n_features,),
            gradient of intercept as a float).
        """
        error = self.Calc_sgmoid(intercept, slope, X) - y
        d_slope = X.T @ error / X.shape[0]
        d_intercept = float(np.mean(error))
        return d_slope, d_intercept

    def normalized_X(self, X: np.ndarray) -> np.ndarray:
        """Standardize features column-wise and store mean/std for prediction.

        NaN values are ignored when computing mean/std and are replaced by
        0 (the mean) after scaling. Zero std is replaced by 1.
        """
        self.mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        self.std = np.where(std == 0, 1, std)
        return self._scale(X)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        """Apply the stored mean/std; missing values become 0."""
        return np.nan_to_num((X - self.mean) / self.std)

    def train(self, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
        """Gradient descent for ONE binary problem on already-scaled X.

        Returns:
            (slope, intercept) of the fitted binary classifier.
        """
        slope = np.zeros(X.shape[1])
        intercept = 0.0
        self.losses = []
        for _ in range(self.iterations):
            d_slope, d_intercept = self.Calc_gradients(intercept, slope, X, Y)
            slope = slope - self.lr * d_slope
            intercept = intercept - self.lr * d_intercept
            self.losses.append(self.Calc_errors(intercept, slope, X, Y))
        return slope, intercept

    def fit(self, X, y):
        """One-vs-all training: one (slope, intercept) per class (house).

        Results are stored in self.weights = {class: {"slope", "intercept"}}.
        """
        X = self.normalized_X(np.asarray(X, dtype=float))
        y = np.asarray(y)
        self.classes = sorted(set(y))
        self.weights = {}
        for cls in self.classes:
            slope, intercept = self.train(X, (y == cls).astype(float))
            self.weights[cls] = {"slope": slope, "intercept": intercept}
        return self

    def save(self, path: str = "weights.json") -> None:
        """Write slope/intercept per house plus the scaling params to JSON."""
        data = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "houses": {
                cls: {"slope": w["slope"].tolist(), "intercept": w["intercept"]}
                for cls, w in self.weights.items()
            },
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str = "weights.json"):
        """Read the JSON file written by save()."""
        with open(path) as f:
            data = json.load(f)
        self.mean = np.array(data["mean"])
        self.std = np.array(data["std"])
        self.weights = {
            cls: {"slope": np.array(w["slope"]), "intercept": w["intercept"]}
            for cls, w in data["houses"].items()
        }
        self.classes = sorted(self.weights)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict the house with the highest sigmoid probability."""
        X = self._scale(np.asarray(X, dtype=float))
        probs = np.column_stack([
            self.Calc_sgmoid(self.weights[c]["intercept"],
                             self.weights[c]["slope"], X)
            for c in self.classes])
        return np.array(self.classes)[np.argmax(probs, axis=1)]
