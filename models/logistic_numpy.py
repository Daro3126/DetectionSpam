import numpy as np
from sklearn.metrics import accuracy_score, classification_report

class LogisticRegressionNumpy:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        return self.sigmoid(np.dot(X, self.weights))

    def loss(self, y, y_pred):
        return -np.mean(y * np.log(y_pred + 1e-10) + (1 - y) * np.log(1 - y_pred + 1e-10))

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        for _ in range(self.epochs):
            predictions = self.predict_proba(X)
            error = y - predictions
            gradient = np.dot(X.T, error)
            self.weights += self.learning_rate * gradient / len(y)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred)
        return acc, report
