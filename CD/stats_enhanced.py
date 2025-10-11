from numpy.typing import ArrayLike
import numpy as np

from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, 
    classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    log_loss, balanced_accuracy_score
)

RESULTS = {}

_EMPTY_ARRAY = np.array(0)

def detect_problem_type(y_test: ArrayLike, y_preds: ArrayLike) -> str:
    """
    Automatically detect if the problem is binary classification, 
    multiclass classification, or regression
    """
    y_test = np.array(y_test)
    y_preds = np.array(y_preds)

    # Check if predictions are continuous (regression)
    if len(np.unique(y_preds)) > 10 and (y_preds.dtype.kind in 'fc'):
        return 'regression'

    # Check number of unique classes
    unique_test = len(np.unique(y_test))
    unique_pred = len(np.unique(y_preds))

    if unique_test == 2 and unique_pred <= 2:
        return 'binary'
    else:
        return 'multiclass'

def benchmark_classification_model(y_test: ArrayLike, y_preds: ArrayLike, y_probs: ArrayLike = _EMPTY_ARRAY,
                                 model_name: str = "classification_model", store_results: bool = True, 
                                 confusion_matrix_display: bool = False, detailed_report: bool = False):
    """
    Enhanced classification benchmarking supporting both binary and multiclass
    """
    y_test = np.array(y_test)
    y_preds = np.array(y_preds)

    # Handle y_probs
    y_probs = np.array(y_probs)

    # Determine problem type
    problem_type = detect_problem_type(y_test, y_preds)

    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_test, y_preds)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_test, y_preds)

    # Handle F1, precision, recall based on problem type
    if problem_type == 'binary':
        metrics['f1'] = f1_score(y_test, y_preds)
        metrics['precision'] = precision_score(y_test, y_preds)
        metrics['recall'] = recall_score(y_test, y_preds)

        # ROC AUC for binary classification
        if y_probs is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_probs)
        else:
            try:
                metrics['roc_auc'] = roc_auc_score(y_test, y_preds)
            except ValueError:
                metrics['roc_auc'] = np.nan
    else:
        # Multiclass - use weighted average
        metrics['f1'] = f1_score(y_test, y_preds, average='weighted')
        metrics['precision'] = precision_score(y_test, y_preds, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_test, y_preds, average='weighted')

        # ROC AUC for multiclass
        if y_probs is not None and y_probs.ndim > 1:
            try:
                metrics['roc_auc'] = roc_auc_score(y_test, y_probs, multi_class='ovr')
            except ValueError:
                metrics['roc_auc'] = np.nan
        else:
            metrics['roc_auc'] = np.nan

    # Log loss if probabilities are provided
    if y_probs is not None:
        try:
            if problem_type == 'binary' and y_probs.ndim == 1:
                # Convert to 2D for binary classification
                y_probs_2d = np.column_stack([1-y_probs, y_probs])
                metrics['log_loss'] = log_loss(y_test, y_probs_2d)
            else:
                metrics['log_loss'] = log_loss(y_test, y_probs)
        except ValueError:
            metrics['log_loss'] = np.nan

    if store_results:
        RESULTS[model_name] = metrics

    # Print results
    print(f"{model_name} ({problem_type} classification):")
    for metric, value in metrics.items():
        if not np.isnan(value):
            print(f"  {metric}: {value:.4f}")

    # Detailed classification report
    if detailed_report:
        print(f"\nDetailed Classification Report for {model_name}:")
        print(classification_report(y_test, y_preds))

    # Confusion matrix
    if confusion_matrix_display:
        cm = confusion_matrix(y_test, y_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.title(f"Confusion Matrix - {model_name}")
        plt.show()

    return metrics

def benchmark_regression_model(y_test: ArrayLike, y_preds: ArrayLike, 
                             model_name: str = "regression_model", store_results: bool = True,
                             plot_predictions: bool = False):
    """
    Regression model benchmarking
    """
    y_test = np.array(y_test)
    y_preds = np.array(y_preds)

    metrics = {}
    metrics['mse'] = mean_squared_error(y_test, y_preds)
    metrics['rmse'] = np.sqrt(metrics['mse'])
    metrics['mae'] = mean_absolute_error(y_test, y_preds)
    metrics['r2'] = r2_score(y_test, y_preds)

    # Additional metrics
    metrics['mape'] = np.mean(np.abs((y_test - y_preds) / y_test)) * 100  # Mean Absolute Percentage Error

    if store_results:
        RESULTS[model_name] = metrics

    # Print results
    print(f"{model_name} (regression):")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

    # Plot predictions vs actual
    if plot_predictions:
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_preds, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Predictions vs Actual - {model_name}')
        plt.show()

    return metrics

def benchmark_model(y_test: ArrayLike, y_preds: ArrayLike, y_probs: ArrayLike = _EMPTY_ARRAY,
                   model_name: str = "model", store_results: bool = True, 
                   confusion_matrix_display: bool = False, detailed_report: bool = False,
                   plot_predictions: bool = False):
    """
    Universal benchmarking function that automatically detects problem type
    and calls appropriate benchmarking function
    """
    problem_type = detect_problem_type(y_test, y_preds)

    if problem_type == 'regression':
        return benchmark_regression_model(y_test, y_preds, model_name, 
                                        store_results, plot_predictions)
    else:
        return benchmark_classification_model(y_test, y_preds, y_probs, model_name, 
                                            store_results, confusion_matrix_display, detailed_report)

def print_result(save_results: bool = False, filename: str = "results.txt"):
    """
    Enhanced result printing with better formatting
    """
    if not RESULTS:
        print("No benchmark results to display.")
        return

    print("\n" + "="*60)
    print("📊 BENCHMARK RESULTS")
    print("="*60)

    if save_results:
        with open(filename, "w") as fp:
            fp.write("BENCHMARK RESULTS\n")
            fp.write("="*50 + "\n\n")

    for model_name, metrics in RESULTS.items():
        print(f"\n🔧 Model: {model_name}")
        if save_results:
            with open(filename, "a") as fp:
                fp.write(f"\nModel: {model_name}\n")

        for metric, value in metrics.items():
            if not np.isnan(value):
                print(f"  {metric:15}: {value:.4f}")
                if save_results:
                    with open(filename, "a") as fp:
                        fp.write(f"  {metric:15}: {value:.4f}\n")

    print("\n" + "="*60)
    if save_results:
        print(f"Results saved to: {filename}")

def compare_models(metric: str = 'accuracy', ascending: bool = False) -> dict:
    """
    Compare models based on a specific metric
    """
    if not RESULTS:
        print("No benchmark results to compare.")
        return {}

    # Filter models that have the specified metric
    valid_results = {name: metrics for name, metrics in RESULTS.items() 
                    if metric in metrics and not np.isnan(metrics[metric])}

    if not valid_results:
        print(f"No models found with metric '{metric}'")
        return {}

    # Sort by metric
    sorted_results = sorted(valid_results.items(), 
                          key=lambda x: x[1][metric], 
                          reverse=not ascending)

    print(f"\n🏆 MODEL RANKING BY {metric.upper()}:")
    print("-" * 40)

    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        print(f"{rank:2d}. {model_name:20s} | {metric}: {metrics[metric]:.4f}")

    return dict(sorted_results)

def clear_results():
    """Clear all stored results"""
    global RESULTS
    RESULTS = {}
    print("All benchmark results cleared.")