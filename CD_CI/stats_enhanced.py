from typing import Union, Dict, Any, Tuple, Optional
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

FOLDER_BASE = "./CD_CI"

import joblib
from pathlib import Path

# Initialize RESULTS with persistent storage
def load_persistent_results():
    """Load RESULTS from ...RESULTS.pkl with fallback"""
    ci_dir = Path(FOLDER_BASE)
    results_file = ci_dir / "RESULTS.pkl"
    ci_dir.mkdir(exist_ok=True)

    try:
        if results_file.exists():
            results = joblib.load(results_file)
            print(f"📂 Loaded {len(results)} historical results from {results_file}")
            return results
        else:
            print("📂 No historical results found, starting fresh")
            return {}
    except Exception as e:
        print(f"⚠️  Error loading results: {e}")
        return {}

def save_persistent_results(results: Dict[str, Dict]):
    """Save RESULTS to ...RESULTS.pkl"""
    ci_dir = Path(FOLDER_BASE)
    results_file = ci_dir / "RESULTS.pkl"
    ci_dir.mkdir(exist_ok=True)

    try:
        joblib.dump(results, results_file)
        print(f"💾 Saved {len(results)} results to {results_file}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")

# Load persistent RESULTS
RESULTS: Dict[str, Dict] = load_persistent_results()

_EMPTY_ARRAY = np.array(0)
_ERR_VAL = 1e-12

###### Custom Metrics ######
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error"""
    return np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + _ERR_VAL)) * 100

def mape(y_true, y_pred):
    """Mean Absolute Percentage Error"""
    return np.mean(np.abs(y_pred - y_true) / (np.abs(y_true) + _ERR_VAL)) * 100
###### ###### ###### ######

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
            try:
                metrics['roc_auc'] = roc_auc_score(y_test, y_probs)
            except ValueError:
                metrics['roc_auc'] = np.nan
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
        # Auto-save to persistent storage
        save_persistent_results(RESULTS)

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
    metrics['smape'] = smape(y_test, y_preds)
    metrics['mape'] = mape(y_test, y_preds)

    if store_results:
        RESULTS[model_name] = metrics
        # Auto-save to persistent storage
        save_persistent_results(RESULTS)

    # Print results
    print(f"{model_name} (regression):")
    for metric, value in metrics.items():
        if not np.isnan(value):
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

def create_top_models_chart(results_dict: Dict[str, Dict], n: int = 5, metric: str|None = None,
                           save_path: str|None = None) -> Dict[str, Any]:
    """
    Create a bar chart visualization of top N models by specified metric

    Args:
        results_dict: Dictionary of model results
        n: Number of top models to show
        metric: Metric to rank by (auto-detected if None)
        save_path: Path to save the chart (optional)

    Returns:
        Dictionary with chart data and metadata
    """
    if not results_dict:
        print("❌ No results to visualize")
        return {}

    # Auto-detect metric based on available metrics
    if metric is None:
        # Check if it's regression or classification
        sample_metrics = list(results_dict.values())[0]
        if 'mse' in sample_metrics:
            metric = 'mse'  # Lower is better for regression
            ascending = True
        else:
            metric = 'accuracy'  # Higher is better for classification
            ascending = False
    else:
        # Determine if lower is better
        loss_metrics = ['mse', 'rmse', 'mae', 'log_loss', 'mape', 'smape']
        ascending = metric.lower() in loss_metrics

    # Filter and sort results
    valid_results = {name: metrics for name, metrics in results_dict.items()
                    if metric in metrics and not np.isnan(metrics[metric])}

    if not valid_results:
        print(f"❌ No models found with metric '{metric}'")
        return {}

    sorted_results = sorted(valid_results.items(),
                          key=lambda x: x[1][metric],
                          reverse=not ascending)

    top_n_results = dict(sorted_results[:n])

    # Create visualization
    model_names = list(top_n_results.keys())
    metric_values = [top_n_results[name][metric] for name in model_names]

    # Create figure
    plt.figure(figsize=(12, 8))

    # Create bar plot with different colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    bars = plt.bar(range(len(model_names)), metric_values,
                  color=colors[:len(model_names)])

    # Customize plot
    plt.title(f'Top {min(n, len(model_names))} Models by {metric.upper()}',
             fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Models', fontsize=12, fontweight='bold')
    plt.ylabel(f'{metric.upper()}', fontsize=12, fontweight='bold')

    # Set x-axis labels
    plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')

    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, metric_values)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,
                height + (max(metric_values) - min(metric_values)) * 0.01,
                f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

    # Add grid for better readability
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Adjust layout
    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Chart saved to: {save_path}")

    plt.show()

    # Return chart data
    chart_data = {
        'metric': metric,
        'ranking_order': 'ascending' if ascending else 'descending',
        'top_models': [],
        'chart_saved': save_path is not None,
        'chart_path': save_path
    }

    for rank, (model_name, metrics) in enumerate(top_n_results.items(), 1):
        chart_data['top_models'].append({
            'rank': rank,
            'model_name': model_name,
            'metric_value': metrics[metric],
            'all_metrics': metrics
        })

    return chart_data

def print_result(save_results: bool = False, filename: str = "results.txt"):
    """
    Enhanced result printing with better formatting
    """
    if not RESULTS:
        print("No benchmark results to display.")
        return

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
    """Clear all stored results and persistent storage"""
    global RESULTS
    RESULTS = {}

    # Also clear persistent storage
    ci_dir = Path("./CI")
    results_file = ci_dir / "RESULTS.pkl"
    if results_file.exists():
        results_file.unlink()
        print("🗑️  Cleared persistent results file")

    print("All benchmark results cleared.")
