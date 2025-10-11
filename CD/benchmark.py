from typing import Union, Dict, Any, Tuple, Optional

from numpy.typing import ArrayLike
import numpy as np

import time
import json
import pickle
from pathlib import Path

# Core ML libraries
try:
    import xgboost as xgb
    from xgboost import DMatrix
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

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
    print(f"  PyTorch: {'✓ Available' if PYTORCH_AVAILABLE else '✗ Not installed'}")
    print(f"  TensorFlow: {'✓ Available' if TENSORFLOW_AVAILABLE else '✗ Not installed'}")

    if not any([XGBOOST_AVAILABLE, PYTORCH_AVAILABLE, TENSORFLOW_AVAILABLE]):
        print("\nWarning: No ML frameworks detected. Install at least one of:")
        print("  pip install xgboost")
        print("  pip install torch")  
        print("  pip install tensorflow")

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
# benchmark.load_pytorch_model(pytorch_model, 'path/to/weights.pth', 'PyTorch_Model')  
# benchmark.load_tensorflow_model('path/to/tf_model.h5', 'TensorFlow_Model')

# Run comparison
results = benchmark.compare_models(X_test, y_test, batch_size=64)

# Save detailed report
benchmark.save_benchmark_report('benchmark_results.json')
"""
    print(example)

# Import the stats module
try:
    from .stats_enhanced import benchmark_model, RESULTS, print_result
except ImportError:
    print("stats_enhanced not importable in becnhmark.\n")
    exit()

class ModelBenchmark:
    """
    A comprehensive benchmarking class for XGBoost, PyTorch, and TensorFlow models.

    Features:
    - Model loading from various formats (pickle, .pth, .h5, etc.)
    - Performance timing and memory usage tracking
    - Standardized prediction interface
    - Model metadata storage
    - Batch processing support
    """

    def __init__(self):
        self.models = {}
        self.performance_metrics = {}
        self.model_metadata = {}

    def load_xgboost_model(self, model_path: str, model_name: str = "xgboost_model") -> bool:
        """Load XGBoost model from file or accept model object directly"""
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed")

        try:
            if isinstance(model_path, str):
                if model_path.endswith('.pkl'):
                    with open(model_path, 'rb') as f:
                        model = pickle.load(f)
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
                    model = tf.keras.models.load_model(model_path) # type: ignore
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

    def predict(self, model_name: str, X_test: ArrayLike|DMatrix, 
               batch_size: int = 32, return_probabilities: bool = False) -> np.ndarray:
        """Make predictions with the specified model"""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")

        model_info = self.models[model_name]
        model = model_info['model']
        model_type = model_info['type']

        if(model_type != 'xgboost'):
            X_test = np.array(X_test)

        len_X_test = -1
        if(isinstance(X_test, DMatrix)):
            len_X_test = X_test.num_row() # type: ignore
        else:
            len_X_test = len(X_test) # type: ignore

        start_time = time.time()

        try:
            if model_type == 'xgboost':
                if hasattr(model, 'predict'):
                    # Scikit-learn style XGBoost
                    if return_probabilities and hasattr(model, 'predict_proba'):
                        predictions = model.predict_proba(X_test)[:, 1]  # Binary classification
                    else:
                        predictions = model.predict(X_test)
                else:
                    # XGBoost Booster
                    dtest = xgb.DMatrix(X_test)
                    predictions = model.predict(dtest)

            elif model_type == 'pytorch':
                model.eval()
                device = model_info.get('device', 'cpu')

                # Convert to tensor
                if not isinstance(X_test, torch.Tensor):
                    X_test = torch.FloatTensor(X_test)

                if device == 'cuda':
                    X_test = X_test.cuda()

                predictions = []
                with torch.no_grad():
                    for i in range(0, len_X_test, batch_size):
                        batch = X_test[i:i+batch_size]
                        output = model(batch)

                        if return_probabilities:
                            output = torch.softmax(output, dim=1)
                            predictions.append(output.cpu().numpy())
                        else:
                            predictions.append(torch.argmax(output, dim=1).cpu().numpy())

                predictions = np.concatenate(predictions)

            elif model_type == 'tensorflow':
                if return_probabilities:
                    predictions = model.predict(X_test, batch_size=batch_size)
                    if predictions.shape[1] > 1:
                        predictions = predictions[:, 1]  # Binary classification
                else:
                    predictions = model.predict(X_test, batch_size=batch_size)
                    predictions = np.argmax(predictions, axis=1)

        except Exception as e:
            print(f"✗ Error during prediction with {model_name}: {e}")
            raise

        end_time = time.time()

        # Store performance metrics
        if model_name not in self.performance_metrics:
            self.performance_metrics[model_name] = []

        self.performance_metrics[model_name].append({
            'prediction_time': end_time - start_time,
            'samples_processed': len_X_test,
            'batch_size': batch_size,
            'throughput': len_X_test / (end_time - start_time)
        })

        print(f"⏱️  {model_name} prediction time: {end_time - start_time:.4f}s for {len_X_test} samples")
        print(f"📈 Throughput: {len_X_test / (end_time - start_time):.2f} samples/second")

        return predictions

    def benchmark_model(self, model_name: str, X_test: ArrayLike|DMatrix, y_test: ArrayLike,
                       batch_size: int = 32, confusion_matrix_display: bool = False,
                       return_probabilities: bool = False) -> Dict[str, float]|None:
        """Run full benchmark including predictions and metrics calculation"""

        len_X_test = -1
        if(isinstance(X_test, DMatrix)):
            len_X_test = X_test.num_row() # type: ignore
        else:
            len_X_test = len(X_test) # type: ignore

        print(f"\n🔧 Benchmarking model: {model_name}")
        print(f"   Framework: {self.models[model_name]['framework']}")
        print(f"   Test samples: {len_X_test}")

        # Make predictions
        try:
            y_pred = self.predict(model_name, X_test, batch_size, return_probabilities)

            # If probabilities were returned for ROC, convert to binary predictions for other metrics
            if return_probabilities:
                y_pred_binary = (y_pred > 0.5).astype(int)
                # Use benchmark_model with probabilities for ROC calculation
                benchmark_model(y_test, y_pred, model_name, 
                              store_results=True, confusion_matrix_display=confusion_matrix_display)
            else:
                benchmark_model(y_test, y_pred, model_name, 
                          store_results=True, confusion_matrix_display=confusion_matrix_display)

        except Exception as e:
            print(f"❌ Failed to benchmark {model_name}: {e}")
            return None

        # TODO update RESULTS WORKING
        #return RESULTS[model_name]

    def compare_models(self, X_test: ArrayLike|DMatrix, y_test: ArrayLike, 
                      batch_size: int = 32, save_results: bool = False) -> Dict[str, Dict]:
        """Benchmark all loaded models and compare results"""

        print("\n" + "="*60)
        print("🏁 STARTING MODEL COMPARISON BENCHMARK")
        print("="*60)

        if not self.models:
            print("❌ No models loaded for comparison")
            return {}

        # Benchmark each model
        for model_name in self.models:
            self.benchmark_model(model_name, X_test, y_test, batch_size)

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
                print(f"    - Throughput: {latest_metrics['throughput']:.2f} samples/sec")

        return RESULTS

    def save_benchmark_report(self, filename: str = "benchmark_report.json"):
        """Save comprehensive benchmark report"""
        report = {
            'models': {name: info for name, info in self.models.items() if 'model' not in info},
            'results': RESULTS,
            'performance_metrics': self.performance_metrics,
            'metadata': self.model_metadata,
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

        print(f"📄 Benchmark report saved to: {filename}")
