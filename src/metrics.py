"""Evaluation metrics, as fixed in the proposal.

Multi-class sentiment: accuracy, macro-F1.
Multi-label emotion:   micro-F1, macro-F1, exact-match accuracy (subset accuracy), Hamming loss.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss


def sentiment_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def emotion_metrics(Y_true, Y_pred) -> dict:
    Y_true, Y_pred = np.asarray(Y_true), np.asarray(Y_pred)
    return {
        "micro_f1": round(float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)), 4),
        "exact_match": round(float((Y_true == Y_pred).all(axis=1).mean()), 4),
        "hamming_loss": round(float(hamming_loss(Y_true, Y_pred)), 4),
    }
