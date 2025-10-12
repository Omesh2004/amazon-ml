""" Model classes """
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


class SimpleNN(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)


class MLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512,256,128], dropout=0.2):
        super().__init__()
        layers = []
        dims = [input_dim] + hidden_dims
        for i in range(len(hidden_dims)):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.BatchNorm1d(dims[i+1]))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    print("ML Framework Availability:")
    print(f"  XGBoost: {'✓ Available' if XGBOOST_AVAILABLE else '✗ Not installed'}")
    print(f"  LightGBM: {'✓ Available' if LIGHTGBM_AVAILABLE else '✗ Not installed'}")
    print(f"  PyTorch: {'✓ Available' if PYTORCH_AVAILABLE else '✗ Not installed'}")
    print(f"  TensorFlow: {'✓ Available' if TENSORFLOW_AVAILABLE else '✗ Not installed'}")