import joblib
from CI import ModelBenchmark, check_framework_availability

import pandas as pd
import models

#check_framework_availability

'''
# Use case: ./run_file.bat TestPipeline.py
'''

X_test: pd.DataFrame = joblib.load("X_test.pkl")
y_test: pd.DataFrame = joblib.load("y_test.pkl")

print(y_test.shape)

# Benchmark object
benchmark = ModelBenchmark()

# Benchmark all variants
#benchmark.load_xgboost_model('./models/xgb_model.json', 'xgboost_model')

#benchmark.load_lightgbm_model('./models/lgbm_model.txt', 'lightgbm_model')

#mlp = models.MLPRegressor(X_test.shape[1])
#benchmark.load_pytorch_model(mlp, './models/model_weights.pth', 'pytorch_model')

# Compare performance
results = benchmark.compare_models(X_test, y_test)