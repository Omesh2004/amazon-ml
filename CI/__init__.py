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

Main Components:
- ModelBenchmark: Core benchmarking class with enhanced features
- stats_enhanced: Enhanced metrics calculation with visualization
- stats: Original compatibility module
"""

# Version information
__version__ = "1.5.0"
__author__ = "Anshurup gupta"
__description__ = "Enhanced ML Model Benchmarking System with LGBM support and visualization"

# Import enhanced classes and functions
try:
    from .stats_enhanced import (
        benchmark_model,
        benchmark_classification_model,
        benchmark_regression_model,
        print_result,
        compare_models,
        clear_results,
        create_top_models_chart,
        get_best_models,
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


# Make key components available at package level
__all__ = [
    # Core classes
    'ModelBenchmark',

    # Benchmarking functions
    'benchmark_model',
    'benchmark_classification_model',
    'benchmark_regression_model',

    # Utility functions
    'print_result',
    'compare_models',
    'clear_results',
    'detect_problem_type',
    'get_best_models',

    # Visualization functions
    'create_top_models_chart',

    # System functions
    'check_framework_availability',
    'quick_start_example',

    # Data
    'RESULTS'
]

if __name__ == "__main__":
    print(f"Enhanced Model Benchmarking System v{__version__}")
    print("="*50)

    check_framework_availability()
    quick_start_example()
