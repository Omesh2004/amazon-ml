from typing import Union, Dict, Any, Tuple, Optional, Literal

from numpy.typing import ArrayLike
import numpy as np
from pandas import DataFrame

import time
import json
import joblib

import matplotlib.pyplot as plt

# Core ML libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

try:
    raise ImportError
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

def check_framework_availability():
    """Check which ML frameworks are available"""
    print("ML Framework Availability:")
    print(f"  XGBoost: {'✓ Available' if XGBOOST_AVAILABLE else '✗ Not installed'}")
    print(f"  LightGBM: {'✓ Available' if LIGHTGBM_AVAILABLE else '✗ Not installed'}")
    print(f"  PyTorch: {'✓ Available' if PYTORCH_AVAILABLE else '✗ Not installed'}")
    print(f"  TensorFlow: {'✓ Available' if TENSORFLOW_AVAILABLE else '✗ Not installed'}")

    if not any([XGBOOST_AVAILABLE, LIGHTGBM_AVAILABLE, PYTORCH_AVAILABLE, TENSORFLOW_AVAILABLE]):
        print("\nWarning: No ML frameworks detected.")

# Quick start function
def quick_start_example():
    """Print a quick start example"""
    example = """
# Quick Start Example
from benchmark import ModelBenchmark

# Initialize benchmark
benchmark = ModelBenchmark()

# Load your trained models (examples)
benchmark.load_xgboost_model('path/to/xgb_model.pkl', 'XGBoost_Model')
benchmark.load_lightgbm_model('path/to/lgb_model.pkl', 'LightGBM_Model')
# benchmark.load_pytorch_model(pytorch_model, 'path/to/weights.pth', 'PyTorch_Model')
# benchmark.load_tensorflow_model('path/to/tf_model.h5', 'TensorFlow_Model')

# Run comparison
results = benchmark.compare_models(X_test, y_test)

# Show top N models with visualization
benchmark.show_top_models(n=5, save_plot=True)

# Save detailed report
benchmark.save_benchmark_report('benchmark_results.json')
"""
    print(example)

# Import the stats module
try:
    from .stats_enhanced import benchmark_model, benchmark_classification_model, benchmark_regression_model, RESULTS, print_result, detect_problem_type
except ImportError:
    print("stats_enhanced not importable in benchmark.\n")
    exit()

class ModelBenchmark:
    """
    A comprehensive benchmarking class for XGBoost, LightGBM, PyTorch, and TensorFlow models.

    Features:
    - Model loading from various formats (pickle, .pth, .h5, etc.)
    - Performance timing and memory usage tracking
    - Standardized prediction interface
    - Model metadata storage
    - Batch processing support
    - LGBM support
    - Segregated benchmarking for classification and regression
    - Top N models visualization
    """

    def __init__(self):
        self.models = {}
        self.performance_metrics = {}
        self.model_metadata = {}
        self.problem_type = None

    def load_xgboost_model(self, model_path: str, model_name: str = "xgboost_model") -> bool:
        """Load XGBoost model from file or accept model object directly"""
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed")

        try:
            if isinstance(model_path, str):
                if model_path.endswith('.pkl'):
                    with open(model_path, 'rb') as f:
                        model = joblib.load(f)
                elif model_path.endswith('.json'):
                    model = xgb.Booster()
                    model.load_model(model_path)
                else:
                    model = xgb.Booster()
                    model.load_model(model_path)
            else:
                # Assume it's already a model object
                model = model_path

            self.models[model_name] = {
                'model': model,
                'type': 'xgboost',
                'framework': 'XGBoost'
            }

            # Store metadata
            if hasattr(model, 'get_params'):
                self.model_metadata[model_name] = getattr(model, 'get_params')()

            print(f"✓ XGBoost model '{model_name}' loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Error loading XGBoost model: {e}")
            return False

    def load_lightgbm_model(self, model_path: Union[str, Any], model_name: str = "lightgbm_model") -> bool:
        """Load LightGBM model from file or accept model object directly"""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM is not installed")

        try:
            if isinstance(model_path, str):
                if model_path.endswith('.pkl'):
                    with open(model_path, 'rb') as f:
                        model = joblib.load(f)
                elif model_path.endswith('.txt'):
                    model = lgb.Booster(model_file=model_path)
                else:
                    model = lgb.Booster(model_file=model_path)
            else:
                # Assume it's already a model object
                model = model_path

            self.models[model_name] = {
                'model': model,
                'type': 'lightgbm', 
                'framework': 'LightGBM'
            }

            # Store metadata
            if hasattr(model, 'params'):
                self.model_metadata[model_name] = getattr(model, 'params')
            elif hasattr(model, 'get_params'):
                self.model_metadata[model_name] = getattr(model, 'get_params')()

            print(f"✓ LightGBM model '{model_name}' loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Error loading LightGBM model: {e}")
            return False

    def load_pytorch_model(self, model: nn.Module, weights_path: str|None = None,
                          model_name: str = "pytorch_model", device: str = "cpu") -> bool:
        """Load PyTorch model with optional weights"""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed")

        try:
            if weights_path:
                # Load weights from file
                if device == "cuda" and torch.cuda.is_available():
                    model.load_state_dict(torch.load(weights_path))
                    model = model.cuda()
                else:
                    model.load_state_dict(torch.load(weights_path, map_location='cpu'))

            model.eval()  # Set to evaluation mode

            self.models[model_name] = {
                'model': model,
                'type': 'pytorch',
                'framework': 'PyTorch',
                'device': device
            }

            # Store metadata
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            self.model_metadata[model_name] = {
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_architecture': str(model),
                'device': device
            }

            print(f"✓ PyTorch model '{model_name}' loaded successfully")
            print(f"  - Total parameters: {total_params:,}")
            print(f"  - Device: {device}")
            return True

        except Exception as e:
            print(f"✗ Error loading PyTorch model: {e}")
            return False

    '''
    def load_tensorflow_model(self, model_path: Union[str, Any],
                            model_name: str = "tensorflow_model") -> bool:
        """Load TensorFlow/Keras model"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is not installed")

        try:
            if isinstance(model_path, str):
                # Load from file
                if model_path.endswith('.h5') or model_path.endswith('.keras'):
                    model = tf.keras.models.load_model(model_path)  # type: ignore
                else:
                    model = tf.saved_model.load(model_path)
            else:
                # Assume it's already a model object
                model = model_path

            self.models[model_name] = {
                'model': model,
                'type': 'tensorflow',
                'framework': 'TensorFlow'
            }

            # Store metadata
            if hasattr(model, 'count_params'):
                total_params = getattr(model, 'count_params')()
                self.model_metadata[model_name] = {
                    'total_parameters': total_params,
                    'model_summary': str(getattr(model, 'summary')()) if hasattr(model, 'summary') else None
                }

            print(f"✓ TensorFlow model '{model_name}' loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Error loading TensorFlow model: {e}")
            return False
    '''

    def predict(self, model_name: str, X_test: ArrayLike,
               return_probabilities: bool = False) -> np.ndarray:
        """Make predictions with the specified model"""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")

        model_info = self.models[model_name]
        model = model_info['model']
        model_type = model_info['type']

        start_time = time.perf_counter()

        try:
            if model_type == 'xgboost':
                if(model_info['framework'] == 'XGBoost'):
                    # XGBoost Booster
                    dtest = xgb.DMatrix(X_test)
                    predictions = model.predict(dtest)
                else:
                    # Scikit-learn style XGBoost
                    if return_probabilities and hasattr(model, 'predict_proba'):
                        predictions = model.predict_proba(X_test)[:, 1]  # Binary classification
                    else:
                        predictions = model.predict(X_test)

            elif model_type == 'lightgbm':
                if hasattr(model, 'predict'):
                    # Scikit-learn style LightGBM
                    if return_probabilities and hasattr(model, 'predict_proba'):
                        predictions = model.predict_proba(X_test)
                        if predictions.ndim > 1 and predictions.shape[1] > 1:
                            predictions = predictions[:, 1]  # Binary classification
                    else:
                        predictions = model.predict(X_test)
                else:
                    # LightGBM Booster
                    predictions = model.predict(X_test)

            elif model_type == 'pytorch':
                model.eval()
                device = model_info.get('device', 'cpu')

                # Convert to tensor
                if(isinstance(X_test, DataFrame)):
                    X_test = X_test.to_numpy() # type: ignore

                X_test = torch.FloatTensor(X_test)
                if device == 'cuda':
                    X_test = X_test.cuda()

                predictions = []
                with torch.no_grad():
                    output = model(X_test)

                    if return_probabilities:
                        output = torch.softmax(output, dim=1)
                        predictions.append(output.cpu().numpy())
                    else:
                        predictions.append(torch.argmax(output, dim=1).cpu().numpy())

                predictions = np.concatenate(predictions)

            elif model_type == 'tensorflow':
                if return_probabilities:
                    predictions = model.predict(X_test)
                    if predictions.shape[1] > 1:
                        predictions = predictions[:, 1]  # Binary classification
                else:
                    predictions = model.predict(X_test)
                    predictions = np.argmax(predictions, axis=1)

        except Exception as e:
            print(f"✗ Error during prediction with {model_name}: {e}")
            raise

        end_time = time.perf_counter()

        # Store performance metrics
        if model_name not in self.performance_metrics:
            self.performance_metrics[model_name] = []

        self.performance_metrics[model_name].append({
            'prediction_time': end_time - start_time,
        })

        print(f"⏱️{model_name} prediction time: {end_time - start_time:.4f}s")

        return predictions

    def benchmark_classification_models(self, X_test: ArrayLike, y_test: ArrayLike,
                                      confusion_matrix_display: bool = False,
                                      return_probabilities: bool = False) -> Dict[str, Dict]:
        """Benchmark all loaded models for classification"""
        print("\n" + "="*60)
        print("🔍 CLASSIFICATION BENCHMARKING")
        print("="*60)

        if not self.models:
            print("❌ No models loaded for comparison")
            return {}

        classification_results = {}

        for model_name in self.models:
            try:
                print(f"\n🔧 Benchmarking classification model: {model_name}")
                print(f"   Framework: {self.models[model_name]['framework']}")

                # Make predictions
                y_pred = self.predict(model_name, X_test, return_probabilities)

                # Use dedicated classification benchmarking
                if return_probabilities:
                    y_pred_binary = (y_pred > 0.5).astype(int)
                    metrics = benchmark_classification_model(
                        y_test, y_pred_binary, y_pred, model_name=model_name,
                        store_results=True, confusion_matrix_display=confusion_matrix_display
                    )
                else:
                    metrics = benchmark_classification_model(
                        y_test, y_pred, model_name=model_name,
                        store_results=True, confusion_matrix_display=confusion_matrix_display
                    )

                classification_results[model_name] = metrics

            except Exception as e:
                print(f"❌ Failed to benchmark {model_name}: {e}")
        return classification_results

    def benchmark_regression_models(self, X_test: ArrayLike, y_test: ArrayLike,
                                   plot_predictions: bool = False) -> Dict[str, Dict]:
        """Benchmark all loaded models for regression"""
        print("\n" + "="*60)
        print("📈 REGRESSION BENCHMARKING")
        print("="*60)

        if not self.models:
            print("❌ No models loaded for comparison")
            return {}

        regression_results = {}

        for model_name in self.models:
            try:
                print(f"\n🔧 Benchmarking regression model: {model_name}")
                print(f"   Framework: {self.models[model_name]['framework']}")

                # Make predictions
                y_pred = self.predict(model_name, X_test, return_probabilities=False)

                # Use dedicated regression benchmarking
                metrics = benchmark_regression_model(
                    y_test, y_pred, model_name=model_name,
                    store_results=True, plot_predictions=plot_predictions
                )

                regression_results[model_name] = metrics

            except Exception as e:
                print(f"❌ Failed to benchmark {model_name}: {e}")
        return regression_results

    def benchmark_model(self, model_name: str, X_test: ArrayLike, y_test: ArrayLike,
                       confusion_matrix_display: bool = False,
                       return_probabilities: bool = False) -> Dict[str, float]|None:
        """Run full benchmark including predictions and metrics calculation"""
        print(f"\n🔧 Benchmarking model: {model_name}")
        print(f"   Framework: {self.models[model_name]['framework']}")

        # Make predictions
        try:
            y_pred = self.predict(model_name, X_test, return_probabilities)
        except Exception as e:
            print(f"❌ Failed to predict for {model_name}: {e}")
            return None

        # Detect problem type and use appropriate benchmarking
        if(self.problem_type is None):
            self.problem_type = detect_problem_type(y_test, y_pred)

        if self.problem_type == 'regression':
            benchmark_regression_model(y_test, y_pred, model_name=model_name, store_results=True)
        else:
            # Classification
            if return_probabilities:
                y_pred_binary = (y_pred > 0.5).astype(int)
                benchmark_classification_model(y_test, y_pred_binary, y_pred, model_name=model_name,
                    store_results=True, confusion_matrix_display=confusion_matrix_display)
            else:
                benchmark_classification_model(y_test, y_pred, model_name=model_name,
                    store_results=True, confusion_matrix_display=confusion_matrix_display)
        return RESULTS[model_name]

    def compare_models(self, X_test: ArrayLike, y_test: ArrayLike, problem_type: Literal['regression', 'binary', 'multiclass']|None = None,
                      save_results: bool = False) -> Dict[str, Dict]:
        """Benchmark all loaded models and compare results"""
        print("\n" + "="*60)
        print("🏁 STARTING MODEL COMPARISON BENCHMARK")
        print("="*60)

        if not self.models:
            print("❌ No models loaded for comparison")
            return {}

        # Set problem type
        self.problem_type = problem_type

        # Benchmark each model
        for model_name in self.models:
            self.benchmark_model(model_name, X_test, y_test)

        # Print comparison results
        print("\n" + "="*60)
        print("📊 BENCHMARK RESULTS SUMMARY")
        print("="*60)
        print_result(save_results)

        # Print performance metrics
        print("\n⚡ PERFORMANCE METRICS:")
        for model_name, metrics_list in self.performance_metrics.items():
            if metrics_list:
                latest_metrics = metrics_list[-1]
                print(f"  {model_name}:")
                print(f"    - Prediction time: {latest_metrics['prediction_time']:.4f}s")

        return RESULTS

    def show_top_models(self, n: int = 5, metric: str|None = None, save_plot: bool = False, 
                       filename: str = "top_models.png") -> Dict[str, Any]:
        """
        Display top N models with lowest losses in bar graphs and save to JSON report

        Args:
            n: Number of top models to display (default: 5)
            metric: Specific metric to rank by. If None, auto-detect based on problem type
            save_plot: Whether to save the plot as an image
            filename: Filename for saved plot

        Returns:
            Dictionary with top N models data
        """
        if not RESULTS:
            print("❌ No benchmark results available. Run compare_models() first.")
            return {}

        # Auto-detect metric based on problem type
        if metric is None:
            if self.problem_type == 'regression':
                metric = 'smape'  # Lower is better for regression
                ascending = True
            else:
                metric = 'accuracy'  # Higher is better for classification
                ascending = False
        else:
            # Determine if lower is better
            loss_metrics = ['mse', 'rmse', 'mae', 'log_loss', 'smape', 'mape']
            ascending = metric.lower() in loss_metrics

        # Filter models that have the specified metric
        valid_results = {name: metrics for name, metrics in RESULTS.items() 
                        if metric in metrics and not np.isnan(metrics[metric])}

        if not valid_results:
            print(f"❌ No models found with metric '{metric}'")
            return {}

        # Sort by metric and get top N
        sorted_results = sorted(valid_results.items(), 
                              key=lambda x: x[1][metric], 
                              reverse=not ascending)

        top_n_results = dict(sorted_results[:n])

        # Create visualization
        model_names = list(top_n_results.keys())
        metric_values = [top_n_results[name][metric] for name in model_names]

        # Create figure
        plt.figure(figsize=(12, 8))

        # Create bar plot
        bars = plt.bar(range(len(model_names)), metric_values, 
                      color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(model_names)])

        # Customize plot
        plt.title(f'Top {min(n, len(model_names))} Models by {metric.upper()}', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Models', fontsize=12, fontweight='bold')
        plt.ylabel(f'{metric.upper()}', fontsize=12, fontweight='bold')

        # Set x-axis labels
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')

        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, metric_values)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metric_values)*0.01,
                    f'{value:.4f}', ha='center', va='bottom', fontweight='bold')

        # Add grid for better readability
        plt.grid(axis='y', alpha=0.3, linestyle='--')

        # Adjust layout
        plt.tight_layout()

        # Save plot if requested
        if save_plot:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"📊 Top models plot saved to: {filename}")

        plt.show()

        # Print ranking
        print(f"\n🏆 TOP {min(n, len(model_names))} MODELS BY {metric.upper()}:")
        print("-" * 50)

        for rank, (model_name, metrics) in enumerate(top_n_results.items(), 1):
            framework = self.models.get(model_name, {}).get('framework', 'Unknown')
            print(f"{rank:2d}. {model_name:25s} | {framework:10s} | {metric}: {metrics[metric]:.4f}")

        # Prepare data for JSON report
        top_models_data = {
            'ranking_metric': metric,
            'ranking_order': 'ascending' if ascending else 'descending',
            'top_models': [],
            'total_models_evaluated': len(RESULTS),
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }

        for rank, (model_name, metrics) in enumerate(top_n_results.items(), 1):
            model_data = {
                'rank': rank,
                'model_name': model_name,
                'framework': self.models.get(model_name, {}).get('framework', 'Unknown'),
                'primary_metric': {
                    'name': metric,
                    'value': metrics[metric]
                },
                'all_metrics': metrics,
                'performance': self.performance_metrics.get(model_name, [{}])[-1] if self.performance_metrics.get(model_name) else {}
            }
            top_models_data['top_models'].append(model_data)

        return top_models_data

    def save_benchmark_report(self, filename: str = "benchmark_report.json"):
        """Save comprehensive benchmark report with top models analysis"""
        # Get top models data
        top_models_data = self.show_top_models(n=min(5, len(RESULTS)), save_plot=False)

        report = {
            'models': {name: info for name, info in self.models.items() if 'model' not in info},
            'results': RESULTS,
            'performance_metrics': self.performance_metrics,
            'metadata': self.model_metadata,
            'top_models_analysis': top_models_data,
            'problem_type': self.problem_type,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }

        # Remove model objects for JSON serialization
        clean_models = {}
        for name, info in self.models.items():
            clean_info = {k: v for k, v in info.items() if k != 'model'}
            clean_models[name] = clean_info
        report['models'] = clean_models

        with open(filename, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"📄 Comprehensive benchmark report saved to: {filename}")
