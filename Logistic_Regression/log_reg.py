import json
import numpy as np
import pandas as pd

class Logistic_Regression:
    """ Logistic Rgression (Same behivour of LR in SkLearn without Regularization) """

    ALGOS = ("gd", "sgd", "mbgd")

    def __init__(self, lr: float =0.1,
            iterations: int = 1000,
            gd_algo: str = "gd",
            random_state: int = 42,
            batch_size: int = 32):
        """Initialize the model hyper-parameters.

        Args:
            lr: Learning rate used by gradient descent.
            iterations: Number of epochs (full passes over the data).
            gd_algo: "gd" (batch: one update per epoch),
                "sgd" (stochastic: one update per sample, shuffled each epoch)
                or "mbgd" (mini-batch: one update per chunk of batch_size
                samples, shuffled each epoch).
            random_state: Seed for the shuffling (None = random).
            batch_size: Chunk size for "mbgd" (ignored by "gd" and "sgd").
        """
        gd_algo = gd_algo.lower()
        if gd_algo not in self.ALGOS:
            raise ValueError(
                f"gd_algo must be one of {self.ALGOS}, got '{gd_algo}'")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(
                f"batch_size must be a positive integer, got {batch_size!r}")
        self.lr = lr
        self.iterations = iterations
        self.gd_algo = gd_algo
        self.random_state = random_state
        self.batch_size = batch_size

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
        """Fit ONE binary problem on already-scaled X with the chosen algo.

        Returns:
            (slope, intercept) of the fitted binary classifier.
        """
        slope = np.zeros(X.shape[1])
        intercept = 0.0
        self.losses = []
        step = {"gd": self._gd_epoch,
                "sgd": self._sgd_epoch,
                "mbgd": self._mbgd_epoch}[self.gd_algo]
        self._rng = np.random.default_rng(self.random_state)
        for _ in range(self.iterations):
            slope, intercept = step(intercept, slope, X, Y)
            self.losses.append(self.Calc_errors(intercept, slope, X, Y))
        return slope, intercept

    def _gd_epoch(self, intercept, slope, X, Y):
        """Batch GD: ONE update using the gradient of the whole dataset."""
        d_slope, d_intercept = self.Calc_gradients(intercept, slope, X, Y)
        return (slope - self.lr * d_slope,
                intercept - self.lr * d_intercept)

    def _sgd_epoch(self, intercept, slope, X, Y):
        """SGD: shuffle, then ONE update per sample (n updates per epoch)."""
        for i in self._rng.permutation(X.shape[0]):
            d_slope, d_intercept = self.Calc_gradients(
                intercept, slope, X[i:i + 1], Y[i:i + 1])
            slope = slope - self.lr * d_slope
            intercept = intercept - self.lr * d_intercept
        return slope, intercept

    def _mbgd_epoch(self, intercept, slope, X, Y):
        """Mini-batch GD: shuffle, then ONE update per chunk of batch_size."""
        idx = self._rng.permutation(X.shape[0])
        for start in range(0, len(idx), self.batch_size):
            batch = idx[start:start + self.batch_size]
            d_slope, d_intercept = self.Calc_gradients(
                intercept, slope, X[batch], Y[batch])
            slope = slope - self.lr * d_slope
            intercept = intercept - self.lr * d_intercept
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
