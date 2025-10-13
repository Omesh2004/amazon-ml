""" Model classes """
# Core ML libraries

import numpy as np
import pandas as pd
import os
from PIL import Image

##### For input features
import joblib
dt = joblib.load('X_train.pkl')
INPUT_FEATURE = dt.shape[1]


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
    from torch import cuda, device, tensor, stack, cat, float32
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

try:
    raise ImportError
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False




class MLP(nn.Module):
    def __init__(self, input_features = INPUT_FEATURE):
        super(MLP,self).__init__()
        self.ff1=nn.Sequential(
            nn.Linear(input_features,128),
            nn.GELU(),
            nn.Linear(128,32),
            nn.GELU(),
            nn.Linear(32,1),
            nn.GELU()
        )

    def forward(self, x):
        return self.ff1(x)

if __name__ == "__main__":
    print("ML Framework Availability:")
    print(f"  XGBoost: {'✓ Available' if XGBOOST_AVAILABLE else '✗ Not installed'}")
    print(f"  LightGBM: {'✓ Available' if LIGHTGBM_AVAILABLE else '✗ Not installed'}")
    print(f"  PyTorch: {'✓ Available' if PYTORCH_AVAILABLE else '✗ Not installed'}")
    print(f"  TensorFlow: {'✓ Available' if TENSORFLOW_AVAILABLE else '✗ Not installed'}")