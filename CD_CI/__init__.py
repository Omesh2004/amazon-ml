"""
Enhanced Model Benchmarking System

A comprehensive Python library for benchmarking machine learning models
across XGBoost, LightGBM, PyTorch, and TensorFlow frameworks.

New Features:
- LightGBM support
- Segregated benchmarking functions for classification and regression
- Top N models visualization with bar charts
- Enhanced JSON reports with top models analysis
- Auto-detection of problem types
- **NEW: Automated model deployment system**

Main Components:
- ModelBenchmark: Core benchmarking class with enhanced features
- stats_enhanced: Enhanced metrics calculation with visualization
- stats: Original compatibility module
- auto_model: Automated deployment system
"""

# Version information
__version__ = "2.0.0"  # Updated version
__author__ = "Anshurup gupta"
__description__ = "Enhanced ML Model Benchmarking System with automated deployment"

# Import enhanced classes and functions
try:
    from .stats_enhanced import (
        benchmark_classification_model,
        benchmark_regression_model,
        print_result,
        compare_models,
        clear_results,
        detect_problem_type,
        RESULTS
    )
except ImportError:
    print("stats_enhanced not importable.\n")
    exit()

try:
    from .benchmark import (
        ModelBenchmark,
        check_framework_availability,
        quick_start_example
    )
except ImportError:
    print("benchmark not importable.\n")
    exit()

# # NEW: Import automated train system
# try:
#     from .automodel_train import (
#         AutoTrain
#     )
# except ImportError:
#     print("automodel_train not importable. Train features disabled.\n")
#     # Don't exit, just disable train features
#     AutoModelTrain = None

# NEW: Import automated deployment system
try:
    from .automodel_deploy import (
        AutoModel,
        load_and_predict
    )
except ImportError:
    print("auto_model not importable. Deployment features disabled.\n")
    # Don't exit, just disable deployment features
    deploy_best_models = None
    AutoModelDeployment = None

# Make key components available at package level
__all__ = [
    # Core classes
    'ModelBenchmark',

    # Benchmarking functions
    'benchmark_classification_model',
    'benchmark_regression_model',

    # Utility functions
    'print_result',
    'compare_models',
    'clear_results',
    'detect_problem_type',

    # System functions
    'check_framework_availability',
    'quick_start_example',

    # Train functions
    #'AutoTrain',

    # Deployment functions
    'AutoModel',
    'load_and_predict',

    # Data
    'RESULTS'
]

if __name__ == "__main__":
    print(f"Enhanced Model Benchmarking System v{__version__}")
    print("="*50)
    check_framework_availability()
    quick_start_example()

    if deploy_best_models is not None:
        print("\n🚀 Automated Deployment System Available!")
        print("Usage: from CI.auto_model import deploy_best_models")
    else:
        print("\n⚠️  Automated Deployment System Disabled")
