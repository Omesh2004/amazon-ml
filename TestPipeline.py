import joblib
from CD import ModelBenchmark, check_framework_availability, quick_start_example

from xgboost import DMatrix
#check_framework_availability
#quick_start_example()

'''
# Use case: ./run_file.bat TestPipeline.py
'''

X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")

# Benchmark object
benchmark = ModelBenchmark()

# Benchmark all variants
benchmark.load_xgboost_model('./weights/xgb_model.json', 'xgboost_model')
benchmark.load_xgboost_model('./weights/xgb_model.json', model_name="same_model")

# Compare performance
results = benchmark.compare_models(X_test, y_test)
benchmark.save_benchmark_report()