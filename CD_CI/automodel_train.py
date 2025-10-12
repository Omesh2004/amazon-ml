from typing import Dict, Any, List, Union, Optional, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import json
from pathlib import Path


# Framework imports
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
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

# Import model classes from models.py
try:
    import models
    MODELS_AVAILABLE = True
except ImportError:
    print("⚠️  models package not available")
    MODELS_AVAILABLE = False

# Sklearn for metrics and preprocessing
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class AutoTrain:
    """
    Automated training class that handles multiple ML frameworks
    with unified interface for training, validation, and model saving
    """

    def __init__(self, output_dir: str = "models"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.trained_models = {}
        self.training_history = {}
        self.best_models = {}

        print(f"🚀 AutoTrain initialized")
        print(f"📁 Output directory: {self.output_dir}")
        self._check_framework_availability()

    def _check_framework_availability(self):
        """Check which frameworks are available"""
        print("\n🔧 Framework Availability:")
        print(f"  XGBoost: {'✅ Available' if XGBOOST_AVAILABLE else '❌ Not installed'}")
        print(f"  LightGBM: {'✅ Available' if LIGHTGBM_AVAILABLE else '❌ Not installed'}")
        print(f"  PyTorch: {'✅ Available' if PYTORCH_AVAILABLE else '❌ Not installed'}")
        print(f"  Models: {'✅ Available' if MODELS_AVAILABLE else '❌ Not available'}")

    def add_xgboost_model(self, model_name: str, params: Dict[str, Any] = None) -> bool:
        """
        Add XGBoost model for training

        Args:
            model_name: Unique name for the model
            params: XGBoost parameters dictionary
        """
        if not XGBOOST_AVAILABLE:
            print(f"❌ XGBoost not available for {model_name}")
            return False

        default_params = {
            'objective': 'reg:squarederror',
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }

        if params:
            default_params.update(params)

        self.trained_models[model_name] = {
            'framework': 'xgboost',
            'model': None,  # Will be created during training
            'params': default_params,
            'status': 'pending'
        }

        print(f"✅ Added XGBoost model: {model_name}")
        return True

    def add_lightgbm_model(self, model_name: str, params: Dict[str, Any] = None) -> bool:
        """
        Add LightGBM model for training

        Args:
            model_name: Unique name for the model
            params: LightGBM parameters dictionary
        """
        if not LIGHTGBM_AVAILABLE:
            print(f"❌ LightGBM not available for {model_name}")
            return False

        default_params = {
            'objective': 'regression',
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': -1,
            'force_row_wise': True
        }

        if params:
            default_params.update(params)

        self.trained_models[model_name] = {
            'framework': 'lightgbm',
            'model': None,  # Will be created during training
            'params': default_params,
            'status': 'pending'
        }

        print(f"✅ Added LightGBM model: {model_name}")
        return True

    def add_pytorch_model(self, model_name: str, model_instance: nn.Module, 
                         criterion: nn.Module = None, optimizer_class = None,
                         optimizer_params: Dict[str, Any] = None,
                         training_params: Dict[str, Any] = None) -> bool:
        """
        Add PyTorch model for training

        Args:
            model_name: Unique name for the model
            model_instance: PyTorch model instance (from models.py)
            criterion: Loss function (default: MSELoss)
            optimizer_class: Optimizer class (default: Adam)
            optimizer_params: Optimizer parameters
            training_params: Training parameters (epochs, batch_size, etc.)
        """
        if not PYTORCH_AVAILABLE:
            print(f"❌ PyTorch not available for {model_name}")
            return False

        # Default criterion
        if criterion is None:
            criterion = nn.MSELoss()

        # Default optimizer
        if optimizer_class is None:
            optimizer_class = optim.Adam

        # Default optimizer params
        default_optimizer_params = {'lr': 0.001, 'weight_decay': 1e-5}
        if optimizer_params:
            default_optimizer_params.update(optimizer_params)

        # Default training params
        default_training_params = {
            'epochs': 100,
            'batch_size': 64,
            'validation_split': 0.2,
            'early_stopping_patience': 10,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu'
        }
        if training_params:
            default_training_params.update(training_params)

        self.trained_models[model_name] = {
            'framework': 'pytorch',
            'model': model_instance,
            'criterion': criterion,
            'optimizer_class': optimizer_class,
            'optimizer_params': default_optimizer_params,
            'training_params': default_training_params,
            'status': 'pending'
        }

        print(f"✅ Added PyTorch model: {model_name}")
        print(f"   Architecture: {model_instance.__class__.__name__}")
        print(f"   Device: {default_training_params['device']}")
        return True

    def train_xgboost_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame = None, y_val: pd.Series = None) -> bool:
        """Train XGBoost model with validation tracking"""
        print(f"\n🏃‍♂️ Training XGBoost model: {model_name}")

        model_info = self.trained_models[model_name]
        start_time = time.time()

        try:
            # Create validation set if not provided
            if X_val is None or y_val is None:
                X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
            else:
                X_train_split, y_train_split = X_train, y_train
                X_val_split, y_val_split = X_val, y_val

            # Create XGBoost model
            model = xgb.XGBRegressor(**model_info['params'])

            # Train with validation monitoring
            eval_set = [(X_train_split, y_train_split), (X_val_split, y_val_split)]
            eval_names = ['train', 'val']

            model.fit(
                X_train_split, y_train_split,
                eval_set=eval_set,
                eval_metric='rmse',
                early_stopping_rounds=10,
                verbose=False
            )

            # Store trained model
            model_info['model'] = model
            model_info['status'] = 'trained'

            # Calculate metrics
            train_pred = model.predict(X_train_split)
            val_pred = model.predict(X_val_split)

            metrics = {
                'train_mse': mean_squared_error(y_train_split, train_pred),
                'train_mae': mean_absolute_error(y_train_split, train_pred),
                'train_r2': r2_score(y_train_split, train_pred),
                'val_mse': mean_squared_error(y_val_split, val_pred),
                'val_mae': mean_absolute_error(y_val_split, val_pred),
                'val_r2': r2_score(y_val_split, val_pred),
                'training_time': time.time() - start_time
            }

            model_info['metrics'] = metrics

            # Store training history for plotting
            if hasattr(model, 'evals_result_'):
                history = model.evals_result_
                self.training_history[model_name] = {
                    'train_rmse': history['validation_0']['rmse'],
                    'val_rmse': history['validation_1']['rmse']
                }

            # Save model
            model_path = self.output_dir / f"{model_name}.pkl"
            joblib.dump(model, model_path)
            model_info['file_path'] = str(model_path)

            print(f"  ✅ Training completed in {metrics['training_time']:.2f}s")
            print(f"  📊 Val R²: {metrics['val_r2']:.4f}, Val MSE: {metrics['val_mse']:.4f}")
            print(f"  💾 Saved to: {model_path}")

            return True

        except Exception as e:
            print(f"  ❌ Training failed: {e}")
            model_info['status'] = 'failed'
            model_info['error'] = str(e)
            return False

    def train_lightgbm_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame = None, y_val: pd.Series = None) -> bool:
        """Train LightGBM model with validation tracking"""
        print(f"\n🏃‍♂️ Training LightGBM model: {model_name}")

        model_info = self.trained_models[model_name]
        start_time = time.time()

        try:
            # Create validation set if not provided
            if X_val is None or y_val is None:
                X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
            else:
                X_train_split, y_train_split = X_train, y_train
                X_val_split, y_val_split = X_val, y_val

            # Create LightGBM model
            model = lgb.LGBMRegressor(**model_info['params'])

            # Train with validation monitoring
            eval_set = [(X_train_split, y_train_split), (X_val_split, y_val_split)]
            eval_names = ['train', 'val']

            model.fit(
                X_train_split, y_train_split,
                eval_set=eval_set,
                eval_metric='rmse',
                eval_names=eval_names,
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
            )

            # Store trained model
            model_info['model'] = model
            model_info['status'] = 'trained'

            # Calculate metrics
            train_pred = model.predict(X_train_split)
            val_pred = model.predict(X_val_split)

            metrics = {
                'train_mse': mean_squared_error(y_train_split, train_pred),
                'train_mae': mean_absolute_error(y_train_split, train_pred),
                'train_r2': r2_score(y_train_split, train_pred),
                'val_mse': mean_squared_error(y_val_split, val_pred),
                'val_mae': mean_absolute_error(y_val_split, val_pred),
                'val_r2': r2_score(y_val_split, val_pred),
                'training_time': time.time() - start_time
            }

            model_info['metrics'] = metrics

            # Store training history for plotting
            if hasattr(model, 'evals_result_'):
                history = model.evals_result_
                self.training_history[model_name] = {
                    'train_rmse': history['train']['rmse'],
                    'val_rmse': history['val']['rmse']
                }

            # Save model (both .pkl and .txt formats)
            model_pkl_path = self.output_dir / f"{model_name}.pkl"
            model_txt_path = self.output_dir / f"{model_name}.txt"

            joblib.dump(model, model_pkl_path)
            model.booster_.save_model(str(model_txt_path))

            model_info['file_path'] = str(model_pkl_path)
            model_info['txt_path'] = str(model_txt_path)

            print(f"  ✅ Training completed in {metrics['training_time']:.2f}s")
            print(f"  📊 Val R²: {metrics['val_r2']:.4f}, Val MSE: {metrics['val_mse']:.4f}")
            print(f"  💾 Saved to: {model_pkl_path} and {model_txt_path}")

            return True

        except Exception as e:
            print(f"  ❌ Training failed: {e}")
            model_info['status'] = 'failed'
            model_info['error'] = str(e)
            return False

    def train_pytorch_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: pd.DataFrame = None, y_val: pd.Series = None) -> bool:
        """Train PyTorch model with validation tracking"""
        print(f"\n🏃‍♂️ Training PyTorch model: {model_name}")

        model_info = self.trained_models[model_name]
        start_time = time.time()

        try:
            model = model_info['model']
            criterion = model_info['criterion']
            training_params = model_info['training_params']
            device = training_params['device']

            # Move model to device
            model = model.to(device)

            # Create optimizer
            optimizer = model_info['optimizer_class'](
                model.parameters(), 
                **model_info['optimizer_params']
            )

            # Create validation set if not provided
            if X_val is None or y_val is None:
                X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                    X_train, y_train, test_size=training_params['validation_split'], random_state=42
                )
            else:
                X_train_split, y_train_split = X_train, y_train
                X_val_split, y_val_split = X_val, y_val

            # Convert to tensors
            X_train_tensor = torch.FloatTensor(X_train_split.values).to(device)
            y_train_tensor = torch.FloatTensor(y_train_split.values).reshape(-1, 1).to(device)
            X_val_tensor = torch.FloatTensor(X_val_split.values).to(device)
            y_val_tensor = torch.FloatTensor(y_val_split.values).reshape(-1, 1).to(device)

            # Create data loaders
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            train_loader = DataLoader(
                train_dataset, 
                batch_size=training_params['batch_size'], 
                shuffle=True
            )

            # Training history
            train_losses = []
            val_losses = []
            best_val_loss = float('inf')
            patience_counter = 0
            best_model_state = None

            print(f"  📊 Training on device: {device}")
            print(f"  🔄 Epochs: {training_params['epochs']}, Batch size: {training_params['batch_size']}")

            # Training loop
            for epoch in range(training_params['epochs']):
                # Training phase
                model.train()
                epoch_train_loss = 0.0

                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()

                avg_train_loss = epoch_train_loss / len(train_loader)
                train_losses.append(avg_train_loss)

                # Validation phase
                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor).item()
                    val_losses.append(val_loss)

                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1

                # Print progress
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"    Epoch {epoch+1:3d}/{training_params['epochs']} | "
                          f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

                # Early stopping
                if patience_counter >= training_params['early_stopping_patience']:
                    print(f"    🛑 Early stopping at epoch {epoch+1}")
                    break

            # Load best model state
            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            # Store trained model
            model_info['model'] = model
            model_info['status'] = 'trained'

            # Calculate final metrics
            model.eval()
            with torch.no_grad():
                train_pred = model(X_train_tensor).cpu().numpy().flatten()
                val_pred = model(X_val_tensor).cpu().numpy().flatten()

            metrics = {
                'train_mse': mean_squared_error(y_train_split, train_pred),
                'train_mae': mean_absolute_error(y_train_split, train_pred),
                'train_r2': r2_score(y_train_split, train_pred),
                'val_mse': mean_squared_error(y_val_split, val_pred),
                'val_mae': mean_absolute_error(y_val_split, val_pred),
                'val_r2': r2_score(y_val_split, val_pred),
                'training_time': time.time() - start_time,
                'final_train_loss': train_losses[-1],
                'final_val_loss': val_losses[-1],
                'best_val_loss': best_val_loss
            }

            model_info['metrics'] = metrics

            # Store training history for plotting
            self.training_history[model_name] = {
                'train_loss': train_losses,
                'val_loss': val_losses
            }

            # Save model weights
            weights_path = self.output_dir / f"{model_name}_weights.pth"
            torch.save(model.state_dict(), weights_path)
            model_info['file_path'] = str(weights_path)

            print(f"  ✅ Training completed in {metrics['training_time']:.2f}s")
            print(f"  📊 Val R²: {metrics['val_r2']:.4f}, Val MSE: {metrics['val_mse']:.4f}")
            print(f"  💾 Saved to: {weights_path}")

            return True

        except Exception as e:
            print(f"  ❌ Training failed: {e}")
            model_info['status'] = 'failed'
            model_info['error'] = str(e)
            return False

    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series,
                  X_val: pd.DataFrame = None, y_val: pd.Series = None) -> Dict[str, bool]:
        """
        Train all registered models

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)

        Returns:
            Dictionary with training results for each model
        """
        print("\n" + "="*80)
        print("🚀 STARTING AUTOMATED TRAINING PIPELINE")
        print("="*80)
        print(f"📊 Training data shape: {X_train.shape}")
        print(f"📊 Target shape: {y_train.shape}")
        print(f"📊 Models to train: {len(self.trained_models)}")

        if X_val is not None:
            print(f"📊 Validation data shape: {X_val.shape}")

        results = {}
        successful_trains = 0

        for model_name, model_info in self.trained_models.items():
            framework = model_info['framework']

            try:
                if framework == 'xgboost':
                    success = self.train_xgboost_model(model_name, X_train, y_train, X_val, y_val)
                elif framework == 'lightgbm':
                    success = self.train_lightgbm_model(model_name, X_train, y_train, X_val, y_val)
                elif framework == 'pytorch':
                    success = self.train_pytorch_model(model_name, X_train, y_train, X_val, y_val)
                else:
                    print(f"❌ Unknown framework: {framework}")
                    success = False

                results[model_name] = success
                if success:
                    successful_trains += 1

            except Exception as e:
                print(f"❌ Unexpected error training {model_name}: {e}")
                results[model_name] = False

        print("\n" + "="*80)
        print("📊 TRAINING SUMMARY")
        print("="*80)
        print(f"✅ Successful: {successful_trains}")
        print(f"❌ Failed: {len(self.trained_models) - successful_trains}")
        print(f"📁 Models saved to: {self.output_dir}")

        return results

    def plot_training_losses(self, save_plot: bool = True, figsize: Tuple[int, int] = (15, 10)):
        """Plot training losses for all models"""
        if not self.training_history:
            print("❌ No training history available")
            return

        n_models = len(self.training_history)
        if n_models == 0:
            return

        # Calculate subplot layout
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols

        plt.figure(figsize=figsize)

        for idx, (model_name, history) in enumerate(self.training_history.items(), 1):
            plt.subplot(rows, cols, idx)

            if 'train_loss' in history:  # PyTorch style
                epochs = range(1, len(history['train_loss']) + 1)
                plt.plot(epochs, history['train_loss'], label='Train Loss', color='blue')
                plt.plot(epochs, history['val_loss'], label='Val Loss', color='red')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
            else:  # XGBoost/LightGBM style
                epochs = range(1, len(history['train_rmse']) + 1)
                plt.plot(epochs, history['train_rmse'], label='Train RMSE', color='blue')
                plt.plot(epochs, history['val_rmse'], label='Val RMSE', color='red')
                plt.xlabel('Iteration')
                plt.ylabel('RMSE')

            plt.title(f'{model_name}')
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            plot_path = self.output_dir / "training_losses.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training losses plot saved to: {plot_path}")

        plt.show()

    def get_training_summary(self) -> Dict[str, Any]:
        """Get comprehensive training summary"""
        summary = {
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'total_models': len(self.trained_models),
            'successful_models': len([m for m in self.trained_models.values() if m['status'] == 'trained']),
            'failed_models': len([m for m in self.trained_models.values() if m['status'] == 'failed']),
            'models': {}
        }

        for model_name, model_info in self.trained_models.items():
            summary['models'][model_name] = {
                'framework': model_info['framework'],
                'status': model_info['status'],
                'metrics': model_info.get('metrics', {}),
                'file_path': model_info.get('file_path'),
                'error': model_info.get('error')
            }

        return summary

    def save_training_summary(self, filename: str = "training_summary.json"):
        """Save training summary to JSON file"""
        summary = self.get_training_summary()
        summary_path = self.output_dir / filename

        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"📄 Training summary saved to: {summary_path}")
        return summary_path

    def list_trained_models(self):
        """List all trained models with their performance"""
        print("\n📋 TRAINED MODELS SUMMARY:")
        print("-" * 80)

        for model_name, model_info in self.trained_models.items():
            status_icon = "✅" if model_info['status'] == 'trained' else "❌"
            print(f"{status_icon} {model_name:25s} | {model_info['framework']:10s} | Status: {model_info['status']}")

            if model_info['status'] == 'trained' and 'metrics' in model_info:
                metrics = model_info['metrics']
                print(f"   📊 Val R²: {metrics.get('val_r2', 0):.4f} | "
                      f"Val MSE: {metrics.get('val_mse', 0):.4f} | "
                      f"Time: {metrics.get('training_time', 0):.1f}s")
            elif model_info['status'] == 'failed':
                print(f"   ❌ Error: {model_info.get('error', 'Unknown error')}")