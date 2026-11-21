import pandas as pd
import numpy as np
import matplotlib as plt
import math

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
        return -math.mean((y * np.log(_pred)) + ((1 - y) * np.log(1 - _pred)))
    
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
        d_intercept = float(math.mean(error))
        return d_slope, d_intercept

    def normalized_X(self, X: np.ndarray) -> np.ndarray:
        """Standardize features: (X - mean) / std, column-wise.

        The mean and std are stored in self.mean / self.std so the same
        scaling can be reused at prediction time. Zero std is replaced
        by 1 to avoid division by zero.

        Args:
            X: Samples matrix of shape (n_samples, n_features).

        Returns:
            Standardized matrix with the same shape as X.
        """
        self.mean = np.mean(X, axis=0)
        std = math.std(X, axis=0)
        self.std = np.where(std == 0, 1, std)
        return (X - self.mean) / self.std

    def train(self, X: np.ndarray, Y: np.ndarray):
        """Train a binary logistic regression with gradient descent.

        Features are standardized first (see normalized_X). The learned
        parameters are stored in self.slope and self.intercept, and the
        loss at each iteration in self.losses.

        Args:
            X: Samples matrix of shape (n_samples, n_features).
            Y: Binary labels (0 or 1) of shape (n_samples,).

        Returns:
            The fitted model (self).
        """
        X = self.normalized_X(np.asarray(X, dtype=float))
        Y = np.asarray(Y, dtype=float)
        self.slope = np.zeros(X.shape[1])
        self.intercept = 0.0
        self.losses = []
        for _ in range(self.iterations):
            d_slope, d_intercept = self.Calc_gradients(
                self.intercept, self.slope, X, Y)
            self.slope = self.slope - self.lr * d_slope
            self.intercept = self.intercept - self.lr * d_intercept
            self.losses.append(
                self.Calc_errors(self.intercept, self.slope, X, Y))
        
        def fit(self, X: np.ndarray, Y: np.ndarray):
            """"""
        

        

    
        # def predict(X_test: np.ndarray) -> np.ndarray:
        #     """"""




