"""How good is a model? A suggestion is only useful if people can trust it."""

import numpy as np
from sklearn.metrics import f1_score

TARGET = 0.85  # a suggestion must be right this often
MINIMUM_ANSWERS = 100  # fewer right answers could be luck


def predict(model, names):
    """Return the best sector of each name, and the confidence of the model."""
    chances = model.predict_proba(names)
    best = chances.argmax(axis=1)
    return model.classes_[best], chances[np.arange(len(best)), best]


def choose_threshold(model, names, sectors, target=TARGET):
    """Return the lowest confidence above which the model is right often enough.

    Use companies that the model has never seen: on those it learned from, it is too confident.
    """
    predicted, confidence = predict(model, names)
    order = np.argsort(-confidence)
    right = (predicted == np.asarray(sectors))[order]
    accuracy = right.cumsum() / np.arange(1, len(right) + 1)
    enough = np.flatnonzero((accuracy >= target) & (np.arange(len(right)) >= MINIMUM_ANSWERS))
    return float(confidence[order][enough[-1]]) if len(enough) else 1.01  # never sure


def measure(model, threshold, names, sectors):
    predicted, confidence = predict(model, names)
    right = predicted == np.asarray(sectors)
    sure = confidence >= threshold
    return {
        "accuracy": float(right.mean()),
        "macro_f1": float(f1_score(sectors, predicted, average="macro", zero_division=0)),
        "answered": float(sure.mean()),
        "accuracy_when_sure": float(right[sure].mean()) if sure.any() else 0.0,
    }
