from typing import Dict, Any
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)


def compute_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
):
    """
    Compute classification + regression-style metrics, as in the paper.
    Accepts lists or arrays and converts to NumPy internally.
    """
    y_true = np.array(y_true, dtype=float)
    y_prob = np.array(y_prob, dtype=float)

    # Binary predictions at given threshold
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mae": float(mean_absolute_error(y_true, y_prob)),
        "mse": float(mean_squared_error(y_true, y_prob)),
    }
    return metrics



def set_seed(seed: int = 42) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
