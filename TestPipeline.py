import joblib
from CI import ModelBenchmark, check_framework_availability

import pandas as pd
import models

from xgboost import DMatrix
#check_framework_availability

'''
# Use case: ./run_file.bat TestPipeline.py
'''

X_test: pd.DataFrame = joblib.load("X_test.pkl")
y_test: pd.DataFrame = joblib.load("y_test.pkl")


# Benchmark object
benchmark = ModelBenchmark()

# Benchmark all variants
benchmark.load_xgboost_model('./models/xgb_model.json', 'xgboost_model')

mlp = models.MLPRegressor(X_test.shape[1])
benchmark.load_pytorch_model(mlp, './models/model_weights.pth', 'pytorch_model')

# Compare performance
results = benchmark.compare_models(X_test, y_test)
benchmark.show_top_models(n = 2)