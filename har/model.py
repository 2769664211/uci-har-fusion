from dataclasses import dataclass

import numpy as np

from .data import LABELS


def softmax(scores):
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def design(features, mean, scale):
    return np.column_stack(((features - mean) / scale, np.ones(len(features))))


@dataclass(frozen=True)
class LogisticModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    iterations: int

    def predict_proba(self, features):
        return softmax(design(features, self.mean, self.scale) @ self.weights)


def fit_logistic(features, labels):
    """Fit multinomial logistic regression with L2 and damped Newton updates."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1
    x = design(features, mean, scale)
    n_features = x.shape[1]
    n_classes = len(LABELS)
    rows = np.arange(len(labels))
    class_indices = labels - 1
    targets = np.eye(n_classes)[class_indices]
    weights = np.zeros((n_features, n_classes))
    penalty = np.ones_like(weights)
    penalty[-1] = 0

    def loss(candidate):
        probabilities = softmax(x @ candidate)
        return -np.log(probabilities[rows, class_indices]).sum() + 0.5 * np.sum(penalty * candidate**2)

    for iteration in range(60):
        probabilities = softmax(x @ weights)
        gradient = x.T @ (probabilities - targets) + penalty * weights
        if np.max(np.abs(gradient)) < 1e-6:
            return LogisticModel(mean, scale, weights, iteration)

        hessian = np.empty((n_classes, n_features, n_classes, n_features))
        for j in range(n_classes):
            for k in range(j, n_classes):
                variance = probabilities[:, j] * ((j == k) - probabilities[:, k])
                block = x.T @ (x * variance[:, None])
                hessian[j, :, k, :] = block
                hessian[k, :, j, :] = block
        hessian = hessian.reshape(weights.size, weights.size) + np.diag(penalty.T.ravel() + 1e-7)
        step = np.linalg.solve(hessian, gradient.T.ravel()).reshape(n_classes, -1).T
        before = loss(weights)
        sufficient_decrease = 1e-4 * np.sum(gradient * step)
        for backtrack in range(60):
            step_size = 0.5**backtrack
            candidate = weights - step_size * step
            if loss(candidate) <= before - step_size * sufficient_decrease:
                weights = candidate
                break
        else:
            raise RuntimeError("Newton line search did not find a descent step")
    raise RuntimeError("Newton fit did not converge")


def fuse(acc, gyro, gyro_missing=None):
    probabilities = (acc + gyro) / 2
    if gyro_missing is not None:
        probabilities[gyro_missing] = acc[gyro_missing]
    return probabilities


def predict_labels(probabilities):
    return probabilities.argmax(axis=1) + 1
