"""Evaluation metrics for classification task.

Computes accuracy, precision, recall, F1, and confusion matrix.
"""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix as sklearn_confusion_matrix
)


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str] = None
) -> Dict[str, float]:
    """Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names (default: ["consistent", "contradict"])
        
    Returns:
        Dictionary of metrics
    """
    if labels is None:
        labels = ["consistent", "contradict"]
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='binary', pos_label='consistent'
    )
    
    # Macro-averaged metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro'
    )
    
    # Confusion matrix
    cm = sklearn_confusion_matrix(y_true, y_pred, labels=labels)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'confusion_matrix': cm.tolist(),
        'support': int(support) if support is not None else len(y_true)
    }
    
    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """Print metrics in a readable format.
    
    Args:
        metrics: Dictionary of metrics from compute_metrics
        prefix: Prefix to add to metric names (e.g., "Train", "Test")
    """
    prefix = f"{prefix} " if prefix else ""
    
    print(f"\n{'='*50}")
    print(f"{prefix}Evaluation Metrics")
    print(f"{'='*50}")
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision:          {metrics['precision']:.4f}")
    print(f"Recall:             {metrics['recall']:.4f}")
    print(f"F1 Score:           {metrics['f1']:.4f}")
    print(f"\nMacro-averaged:")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"F1 Score (macro):   {metrics['f1_macro']:.4f}")
    print(f"\nConfusion Matrix:")
    cm = np.array(metrics['confusion_matrix'])
    print(f"                  Predicted")
    print(f"                  consistent  contradict")
    print(f"Actual consistent    {cm[0,0]:4d}        {cm[0,1]:4d}")
    print(f"       contradict    {cm[1,0]:4d}        {cm[1,1]:4d}")
    print(f"{'='*50}\n")


def compute_confidence_calibration(
    y_true: List[str],
    y_pred: List[str],
    confidences: List[float],
    n_bins: int = 10
) -> Tuple[float, np.ndarray]:
    """Compute expected calibration error (ECE).
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        confidences: Prediction confidence scores
        n_bins: Number of bins for calibration
        
    Returns:
        Tuple of (ECE, bin_accuracies)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    confidences = np.array(confidences)
    
    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    bin_accs = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = (y_true[in_bin] == y_pred[in_bin]).mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            bin_accs.append(accuracy_in_bin)
        else:
            bin_accs.append(0.0)
    
    return ece, np.array(bin_accs)
