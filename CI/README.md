# Model Benchmarking System

A comprehensive Python library for benchmarking XGBoost, PyTorch, and TensorFlow models with unified performance metrics and comparison capabilities.

## Features

- **Multi-Framework Support**: XGBoost, PyTorch, and TensorFlow
- **Automatic Problem Detection**: Binary classification, multiclass classification, and regression
- **Performance Metrics**: Timing, throughput, and memory usage tracking
- **Comprehensive Evaluation**: Accuracy, F1-score, precision, recall, ROC AUC, confusion matrices, and more
- **Model Comparison**: Side-by-side comparison of different models
- **Report Generation**: JSON reports with detailed results
- **Batch Processing**: Configurable batch sizes for efficient inference

## File Structure

```
your_project/
│
├── __init__.py              # Makes the directory a package
├── stats.py                 # Your original stats module (kept for compatibility)
├── stats_enhanced.py        # Enhanced stats with multiclass and regression support
├── benchmark.py             # Main benchmarking system
├── usage_example.py         # Comprehensive usage examples
└── README.md               # This documentation
```

## Installation Requirements

```bash
# Core requirements
pip install numpy scikit-learn matplotlib

# Optional framework-specific requirements
pip install xgboost          # For XGBoost models
pip install torch            # For PyTorch models  
pip install tensorflow       # For TensorFlow models
```

## Quick Start

### Basic Usage

```python
from benchmark import ModelBenchmark

# Initialize the benchmark system
benchmark = ModelBenchmark()

# Load your trained models
benchmark.load_xgboost_model('path/to/model.pkl', 'xgb_model')
benchmark.load_pytorch_model(pytorch_model, 'path/to/weights.pth', 'pytorch_model')
benchmark.load_tensorflow_model('path/to/model.h5', 'tf_model')

# Run benchmarks
results = benchmark.compare_models(X_test, y_test, batch_size=64)

# Save comprehensive report
benchmark.save_benchmark_report('my_benchmark_results.json')
```

### Advanced Usage

```python
# Individual model benchmarking
benchmark.benchmark_model('my_model', X_test, y_test, 
                         confusion_matrix_display=True,
                         return_probabilities=True)

# Performance-focused predictions
predictions = benchmark.predict('my_model', X_test, batch_size=128)

# Model comparison and ranking
from stats_enhanced import compare_models
compare_models('f1', ascending=False)  # Rank by F1 score
```

## Supported Model Types

### XGBoost Models
- Pickle files (.pkl)
- JSON files (.json)  
- XGBoost Booster objects
- Scikit-learn style XGBoost models

```python
# From file
benchmark.load_xgboost_model('model.pkl', 'xgb_from_file')

# From object
benchmark.load_xgboost_model(trained_xgb_model, 'xgb_from_object')
```

### PyTorch Models
- Model architecture + weights
- CPU and GPU support
- Automatic device detection

```python
# Load model with weights
benchmark.load_pytorch_model(model, 'weights.pth', 'pytorch_model', device='cuda')

# Load model without separate weights file
benchmark.load_pytorch_model(trained_model, model_name='pytorch_model')
```

### TensorFlow/Keras Models
- Keras .h5 files
- SavedModel format
- Keras model objects

```python
# From file
benchmark.load_tensorflow_model('model.h5', 'tf_model')

# From object
benchmark.load_tensorflow_model(trained_model, 'tf_from_object')
```

## Metrics Supported

### Classification Metrics
- **Accuracy**: Overall correctness
- **Balanced Accuracy**: Accounts for class imbalance
- **F1 Score**: Harmonic mean of precision and recall
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives) 
- **ROC AUC**: Area under the receiver operating curve
- **Log Loss**: Logarithmic loss for probability predictions
- **Confusion Matrix**: Visual breakdown of predictions

### Regression Metrics
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

### Performance Metrics
- **Prediction Time**: Time taken for inference
- **Throughput**: Samples processed per second
- **Model Parameters**: Count of trainable parameters (for neural networks)
- **Memory Usage**: Model size and memory footprint

## Example Workflows

### 1. Model Development Workflow

```python
# Train multiple model variants
xgb_v1 = train_xgboost_model(params_v1)
xgb_v2 = train_xgboost_model(params_v2)
pytorch_model = train_pytorch_model()

# Benchmark all variants
benchmark = ModelBenchmark()
benchmark.load_xgboost_model(xgb_v1, 'XGB_V1')
benchmark.load_xgboost_model(xgb_v2, 'XGB_V2')  
benchmark.load_pytorch_model(pytorch_model, model_name='PyTorch_V1')

# Compare performance
results = benchmark.compare_models(X_test, y_test)
```

### 2. Production Model Selection

```python
# Load candidate models
benchmark = ModelBenchmark()
benchmark.load_xgboost_model('production_xgb.pkl', 'Production_XGB')
benchmark.load_tensorflow_model('candidate_tf.h5', 'Candidate_TF')

# Focus on inference speed and accuracy
for model_name in benchmark.models:
    results = benchmark.benchmark_model(
        model_name, X_test, y_test, 
        batch_size=1000  # Large batches for speed testing
    )

# Generate detailed report
benchmark.save_benchmark_report('production_model_comparison.json')
```

### 3. Research Experiment Tracking

```python
# Compare different architectures
models = {
    'ResNet_Small': resnet_small,
    'ResNet_Large': resnet_large, 
    'Transformer': transformer_model,
    'XGBoost_Baseline': xgb_baseline
}

benchmark = ModelBenchmark()
for name, model in models.items():
    if 'XGBoost' in name:
        benchmark.load_xgboost_model(model, name)
    else:
        benchmark.load_pytorch_model(model, model_name=name)

# Detailed analysis with visualizations
results = benchmark.compare_models(X_test, y_test, save_results=True)

# Rank by multiple criteria
from stats_enhanced import compare_models
compare_models('accuracy')
compare_models('f1')
```

## Advanced Features

### Custom Metrics Integration

You can extend the system by modifying `stats_enhanced.py`:

```python
def benchmark_model_custom(y_test, y_pred, custom_metric_func):
    # Your custom benchmarking logic
    custom_score = custom_metric_func(y_test, y_pred)
    # Add to results...
```

### Batch Processing Optimization

```python
# Optimize batch size for your hardware
for batch_size in [32, 64, 128, 256]:
    start_time = time.time()
    predictions = benchmark.predict('my_model', X_test, batch_size=batch_size)
    elapsed = time.time() - start_time
    print(f"Batch size {batch_size}: {elapsed:.4f}s")
```

### Cross-Validation Integration

```python
from sklearn.model_selection import cross_val_score

# Use with scikit-learn compatible models
def cv_benchmark(model, X, y):
    scores = cross_val_score(model, X, y, cv=5)
    return {'cv_mean': scores.mean(), 'cv_std': scores.std()}
```

## Best Practices

1. **Model Loading**: Always check return values from load functions
2. **Memory Management**: Use appropriate batch sizes for your hardware
3. **Reproducibility**: Set random seeds for consistent results
4. **Documentation**: Save benchmark reports for later reference
5. **Validation**: Use held-out test sets for final evaluation

## Troubleshooting

### Common Issues

**ImportError for frameworks**: Install the required framework
```bash
pip install xgboost  # or torch, tensorflow
```

**CUDA errors with PyTorch**: Specify device explicitly
```python
benchmark.load_pytorch_model(model, device='cpu')
```

**Memory errors**: Reduce batch size
```python
benchmark.predict('model', X_test, batch_size=16)
```

**Inconsistent metrics**: Ensure label encoding is consistent across models

## Contributing

The system is designed to be extensible. To add support for new frameworks:

1. Add framework detection in `benchmark.py`
2. Implement `load_framework_model()` method
3. Add prediction logic in `predict()` method
4. Update documentation

## License

This benchmarking system is provided as-is for educational and research purposes.
