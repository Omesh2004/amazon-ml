"""
Model Benchmarking System

A comprehensive Python library for benchmarking machine learning models
across XGBoost, PyTorch, and TensorFlow frameworks.

Main Components:
- ModelBenchmark: Core benchmarking class
- stats_enhanced: Enhanced metrics calculation
- stats: Original compatibility module

Usage:
    from benchmark import ModelBenchmark

    benchmark = ModelBenchmark()
    benchmark.load_xgboost_model('model.pkl', 'my_model')
    results = benchmark.compare_models(X_test, y_test)
"""

# Import main classes and functions for easy access
try:
    from .stats_enhanced import (
        benchmark_model, 
        benchmark_classification_model, 
        benchmark_regression_model,
        print_result, 
        compare_models, 
        clear_results,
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

# Make key components available at package level
__all__ = [
    'ModelBenchmark',
    'benchmark_model',
    'benchmark_classification_model', 
    'benchmark_regression_model',
    'print_result',
    'compare_models',
    'clear_results',
    'RESULTS',

    'check_framework_availability',
    'quick_start_example'
]