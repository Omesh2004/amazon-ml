from typing import Union, Dict, Any, Tuple, Optional, Literal
from numpy.typing import ArrayLike
import numpy as np

from pandas import DataFrame
import time
import json
import joblib

import matplotlib.pyplot as plt
import os
import shutil
from pathlib import Path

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

# NEW: Deploy best models automatically
benchmark.deploy_best_models(n=5, base_models_dir='trained_models')

# Save detailed report
benchmark.save_benchmark_report('benchmark_results.json')
"""
    print(example)

# Import the stats module
try:
    from .stats_enhanced import ( 
        benchmark_classification_model, 
        benchmark_regression_model, 
        print_result, 
        detect_problem_type,
        RESULTS
        )
except ImportError:
    print("stats_enhanced not importable in benchmark.\n")
    exit()

##########################################
from PIL import Image
from torch import float32

device = 'cuda' if(torch.cuda.is_available()) else 'cpu'

class CNN_Block(nn.Module):
    def __init__(self):
        super(CNN_Block,self).__init__()
        self.training = False

        self.cn=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32,kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(num_features=32),
            nn.AvgPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=32,out_channels=16,kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(num_features=16),
            nn.AvgPool2d(kernel_size=2,stride=2),

            nn.Conv2d(in_channels=16,out_channels=8,kernel_size=3),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(num_features=8),
            nn.AvgPool2d(kernel_size=2,stride=2),

            nn.Flatten(),

            nn.Linear(800,64),
            nn.GELU(),
            nn.BatchNorm1d(num_features=64),
            nn.Linear(64,32),
            nn.GELU(),
        )

    def forward(self,x):
        #Naively Extracting
        images=[]

        for i in range(x.size(0)):
            image_name=str(int(x[i].item()))+'.jpg'
            if(self.training):
                image_path='./data/train/images_processed/'+image_name
            else:
                image_path='./data/test/images_processed/'+image_name

            if os.path.exists(image_path):
                try:
                    image=torch.tensor(np.array(np.split(np.array(Image.open(image_path)),indices_or_sections=3,axis=2)),dtype=float32).squeeze(-1).to(device)
                    images.append(image)
                except:
                    image=np.zeros((3,100,100)).to(device) # type: ignore
                    images.append(image)
            else:
                image=np.zeros((3,100,100)).to(device) # type: ignore
                images.append(image)

        image_tensor=torch.stack(images).to(device)

        return self.cn(image_tensor)
    
CNN_FEATURE_EXTRACTOR = CNN_Block()
CNN_FEATURE_EXTRACTOR.eval()
##########################################

class ModelBenchmark:
    def __init__(self):
        self.models = {}
        self.performance_metrics = {}
        self.model_metadata = {}
        self.problem_type = None
        self.model_file_paths = {}  # Track original file paths for deployment

    def load_xgboost_model(self, model_path: str|xgb.Booster, model_name: str = "xgboost_model") -> bool:
        """Load XGBoost model from file or accept model object directly"""
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed")

        try:
            original_path = None
            if isinstance(model_path, str):
                original_path = model_path  # Store original path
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
                'class': str(model.__class__.__name__),
                'framework': 'XGBoost'
            }

            # Store original file path for later deployment
            if original_path:
                self.model_file_paths[model_name] = original_path

            # Store metadata
            if hasattr(model, 'get_params'):
                self.model_metadata[model_name] = getattr(model, 'get_params')()

            print(f"✓ XGBoost model '{model_name}' loaded successfully")
            return True

        except Exception as e:
            print(f"✗ Error loading XGBoost model: {e}")
            return False

    def load_lightgbm_model(self, model_path: str|lgb.Booster, model_name: str = "lightgbm_model") -> bool:
        """Load LightGBM model from file or accept model object directly"""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM is not installed")

        try:
            original_path = None
            if isinstance(model_path, str):
                original_path = model_path  # Store original path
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
                'class': str(model.__class__.__name__),
                'framework': 'LightGBM'
            }

            # Store original file path for later deployment
            if original_path:
                self.model_file_paths[model_name] = original_path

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
                # Store weights path for deployment
                self.model_file_paths[model_name] = weights_path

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
                'class': str(model.__class__.__name__),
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

    # TODO changes for image processing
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

        print(f"⏱️ {model_name} prediction time: {end_time - start_time:.4f}s")

        return predictions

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

    def get_best_models_for_deployment(self, n: int = 5) -> list[Dict[str, Any]]:
        """
        Get top N models ranked by priority: SMAPE -> R² -> MSE

        Args:
            n: Number of best models to return (default: 5)

        Returns:
            List of model info dictionaries sorted by performance
        """
        if not RESULTS:
            print("❌ No benchmark results available. Run compare_models() first.")
            return []

        print(f"\n🔍 Selecting top {n} models for deployment...")
        print("📊 Ranking priority: SMAPE (lower) → R² (higher) → MSE (lower)")

        # Create a comprehensive ranking system
        model_scores = {}

        for model_name, metrics in RESULTS.items():
            score = 0
            ranking_info = []

            # Priority 1: SMAPE (lower is better)
            if 'smape' in metrics and not np.isnan(metrics['smape']):
                score += metrics['smape'] * 1000  # Weight: 1000
                ranking_info.append(f"SMAPE: {metrics['smape']:.4f}")

            # Priority 2: R² (higher is better, so subtract from large number)
            if 'r2' in metrics and not np.isnan(metrics['r2']):
                score += (1 - metrics['r2']) * 100  # Weight: 100 
                ranking_info.append(f"R²: {metrics['r2']:.4f}")

            # Priority 3: MSE (lower is better)
            if 'mse' in metrics and not np.isnan(metrics['mse']):
                score += metrics['mse'] * 1  # Weight: 1
                ranking_info.append(f"MSE: {metrics['mse']:.4f}")

            if ranking_info:  # Only include models with valid metrics
                model_scores[model_name] = {
                    'composite_score': score,
                    'metrics': metrics,
                    'ranking_info': ' | '.join(ranking_info)
                }

        if not model_scores:
            print("❌ No models with valid regression metrics found")
            return []

        # Sort by composite score (lower is better)
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1]['composite_score'])

        # Get top N models
        best_models = []
        for rank, (model_name, score_info) in enumerate(sorted_models[:n], 1):
            model_info = {
                'rank': rank,
                'model_name': model_name,
                'framework': self.models.get(model_name, {}).get('framework', 'Unknown'),
                'class': self.models.get(model_name, {}).get('class', 'Unknown'),
                'composite_score': score_info['composite_score'],
                'metrics': score_info['metrics'],
                'ranking_info': score_info['ranking_info'],
                'file_path': self.model_file_paths.get(model_name),
                'model_type': self.models.get(model_name, {}).get('type', 'unknown')
            }
            best_models.append(model_info)

            print(f"  {rank}. {model_name:25s} | {model_info['framework']:10s} | {score_info['ranking_info']}")

        return best_models

    def deploy_best_models(self, n: int = 5, base_models_dir: str = "models", deployment_folder: str = "best_models") -> Dict[str, Any]:
        """
        Deploy top N models to models/best_models/, overwriting previous contents,
        and write deployment_summary.json with model info from RESULTS.
        """
        print(f"\n🚀 Deploying top {n} models...")

        # Get best models using existing method
        best_models = self.get_best_models_for_deployment(n)

        if not best_models:
            print("❌ No models available for deployment")
            return {"success": 0, "fail": 0, "deployed_models": []}

        # Setup deployment directory (clean slate)
        deploy_dir = Path(base_models_dir) / deployment_folder
        if deploy_dir.exists():
            shutil.rmtree(deploy_dir)
        deploy_dir.mkdir(parents=True)

        summary = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "deployed_models": [],
            "success": 0,
            "fail": 0
        }

        for model_info in best_models:
            model_name = model_info["model_name"]
            rank = model_info["rank"]

            print(f"📦 Deploying Rank {rank}: {model_name}")

            # Create model folder
            model_folder = deploy_dir / f"rank_{rank}_{model_name}"
            model_folder.mkdir(exist_ok=True)

            record = {
                "name": model_name,
                "rank": rank, 
                "framework": model_info["framework"],
                "class": model_info['class'],
                "model_type": model_info["model_type"],
                "metrics": model_info["metrics"],
                "files": [],
                "status": "fail"
            }

            try:
                # Get original file path from tracked paths
                original_path = self.model_file_paths.get(model_name)

                if original_path and Path(original_path).exists():
                    src_file = Path(original_path)
                    dst_file = model_folder / src_file.name

                    # Copy the model file
                    shutil.copy2(src_file, dst_file)
                    record["files"].append(src_file.name)
                    record["status"] = "success"

                    print(f"  ✅ Copied {src_file.name}")
                    summary["success"] += 1
                else:
                    record["status"] = "fail"
                    record["error"] = f"Original file not found: {original_path}"
                    print(f"  ❌ File not found: {original_path}")
                    summary["fail"] += 1

            except Exception as e:
                record["status"] = "fail"
                record["error"] = str(e)
                print(f"  ❌ Error copying {model_name}: {e}")
                summary["fail"] += 1

            summary["deployed_models"].append(record)

        # Save deployment summary
        summary_path = deploy_dir / "deployment_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"\n📊 Deployment Summary:")
        print(f"  ✅ Success: {summary['success']}")
        print(f"  ❌ Failed: {summary['fail']}")
        print(f"  📄 Summary saved: {summary_path}")
        return summary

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