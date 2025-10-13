import joblib
from CD_CI import ModelBenchmark, check_framework_availability
from CD_CI.automodel_deploy import load_and_predict
import pandas as pd
import model

#check_framework_availability

'''
# Use case: ./run_file.bat TestPipeline.py
'''

X_test: pd.DataFrame = joblib.load("X_test.pkl")
y_test: pd.DataFrame = joblib.load("y_test.pkl")

# Benchmark object
benchmark = ModelBenchmark()

# Benchmark all variants
benchmark.load_xgboost_model('./models/xgb.json')

#benchmark.load_lightgbm_model('./models/lgbm_model.txt', 'lightgbm_model')

mlp = model.MLP(X_test.shape[1])
benchmark.load_pytorch_model(mlp, './models/model_weights.pth', 'pytorch_model')

# Compare performance
benchmark.compare_models(X_test, y_test)

# Deploy best models
benchmark.deploy_best_models(n=5)
exit()

# Auto-predict with deployed models
deployment_df: pd.DataFrame = joblib.load("deployment_test.pkl")
predictions = load_and_predict(deployment_df)

print("✅ Done! for deployment_test.csv")