"""
Simple auto model loader that:
1. Reads deployment_summary.json to get best models info
2. Loads models based on framework/type (not file extension)
3. Generates predictions and saves ranked CSVs: deployed_{rank}.csv
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from .benchmark import ModelBenchmark

DEFAULT_PRICE = 8

# Import models for PyTorch loading
try:
    #import models
    MODELS_AVAILABLE = True
except ImportError:
    print("⚠️  models package not available for PyTorch loading")
    MODELS_AVAILABLE = False

class AutoModel:
    """
    Simple auto model loader that reads deployment_summary.json and loads best models
    """

    def __init__(self, models_dir: str = "models", deployment_folder: str = "best_models"):
        self.models_dir = Path(models_dir)
        self.deployment_dir = self.models_dir / deployment_folder
        self.benchmark = ModelBenchmark()
        self.loaded_models = {}

    def load_deployment_summary(self) -> Dict[str, Any]:
        """Load deployment_summary.json"""
        summary_path = self.deployment_dir / "deployment_summary.json"

        if not summary_path.exists():
            raise FileNotFoundError(f"deployment_summary.json not found at {summary_path}")

        with open(summary_path, 'r') as f:
            summary = json.load(f)

        print(f"📂 Loaded deployment summary: {len(summary['deployed_models'])} models")
        return summary

    def load_deployed_models(self) -> Dict[str, Dict]:
        """
        Load all deployed models based on deployment_summary.json
        Uses framework and model_type instead of file extensions
        """
        print("\n🔧 Loading deployed models...")

        summary = self.load_deployment_summary()
        successful_loads = 0

        for model_record in summary["deployed_models"]:
            if model_record["status"] != "success":
                print(f"  ⏭️  Skipping failed deployment: {model_record['name']}")
                continue

            model_name = model_record["name"]
            rank = model_record["rank"]
            framework = model_record.get("framework", "Unknown")
            model_type = model_record.get("model_type", "unknown")

            # Find model folder and files
            model_folder = self.deployment_dir / f"rank_{rank}_{model_name}"
            if not model_folder.exists():
                print(f"  ❌ Model folder not found: {model_folder}")
                continue

            # Find model files
            model_files = [f for f in model_folder.iterdir() if f.is_file() and f.suffix != '.json']

            if not model_files:
                print(f"  ❌ No model files found in {model_folder}")
                continue

            # Load based on framework and type (not file extension)
            model_file = model_files[0]  # Use first model file
            loaded = False

            try:
                print(f"  🔧 Loading Rank {rank}: {model_name} ({framework}, {model_type})")

                if framework == "XGBoost" and model_type == "xgboost":
                    loaded = self.benchmark.load_xgboost_model(str(model_file), model_name)

                elif framework == "LightGBM" and model_type == "lightgbm":
                    loaded = self.benchmark.load_lightgbm_model(str(model_file), model_name)

                elif framework == "PyTorch" and model_type == "pytorch":
                    if MODELS_AVAILABLE:
                        # Create model architecture - you may need to adjust input_dim
                        mlp_model = models.MLPRegressor(input_dim=10)  # Default, adjust as needed
                        loaded = self.benchmark.load_pytorch_model(mlp_model, str(model_file), model_name)
                    else:
                        print(f"    ❌ models package not available for PyTorch loading")

                else:
                    # Fallback: try to detect by file extension as last resort
                    ext = model_file.suffix.lower()
                    if ext == '.pkl':
                        # Try XGBoost first, then LightGBM
                        loaded = self.benchmark.load_xgboost_model(str(model_file), model_name)
                        if not loaded:
                            loaded = self.benchmark.load_lightgbm_model(str(model_file), model_name)
                    elif ext == '.txt':
                        loaded = self.benchmark.load_lightgbm_model(str(model_file), model_name)
                    elif ext == '.json':
                        loaded = self.benchmark.load_xgboost_model(str(model_file), model_name)
                    elif ext == '.pth' and MODELS_AVAILABLE:
                        mlp_model = models.MLPRegressor(input_dim=10)
                        loaded = self.benchmark.load_pytorch_model(mlp_model, str(model_file), model_name)

                if loaded:
                    self.loaded_models[model_name] = {
                        'rank': rank,
                        'framework': framework,
                        'model_type': model_type,
                        'metrics': model_record.get('metrics', {}),
                        'files': model_record['files']
                    }
                    successful_loads += 1
                    print(f"    ✅ Successfully loaded {model_name}")
                else:
                    print(f"    ❌ Failed to load {model_name}")

            except Exception as e:
                print(f"    ❌ Error loading {model_name}: {e}")

        print(f"\n📊 Successfully loaded {successful_loads} models")
        return self.loaded_models

    def predict_all(self, test_data: pd.DataFrame, output_dir: str|None = None) -> Dict[str, np.ndarray]:
        """
        Generate predictions for all loaded models and save as deployed_{rank}.csv

        Args:
            test_data: DataFrame with test features
            output_dir: Directory to save CSV files (default: deployment_dir/predictions)

        Returns:
            Dictionary with model_name -> predictions
        """
        print("\n🔮 Generating predictions for all deployed models...")

        if not self.loaded_models:
            print("❌ No models loaded. Call load_deployed_models() first.")
            return {}

        # Setup output directory
        if output_dir is None:
            output_path = self.deployment_dir / "predictions"
        else:
            output_path = Path(output_dir)

        output_path.mkdir(exist_ok=True)

        predictions = {}

        print(f"📊 Test data shape: {test_data.shape}")

        for model_name, model_info in self.loaded_models.items():
            rank = model_info['rank']
            framework = model_info['framework']

            try:
                print(f"\n🔮 Predicting with Rank {rank}: {model_name} ({framework})")

                # Generate predictions
                preds = self.benchmark.predict(model_name, test_data)
                predictions[model_name] = preds

                # Create CSV DataFrame

                pred_df = pd.DataFrame({'price': preds})
                idx_df = pd.read_csv('../data/test/test.csv', usecols=['sample_id'])

                # Save to ranked CSV file
                csv_filename = f"deployed_{rank}.csv"
                csv_path = output_path / csv_filename

                pred_df = pd.concat([idx_df, pred_df], axis= 1)
                pred_df.to_csv(csv_path, index=False)
                pred_df.loc[pred_df['price'] < 0] = DEFAULT_PRICE

                print(f"  ✅ Generated {len(preds)} predictions")
                print(f"  📊 Stats: min={preds.min():.4f}, max={preds.max():.4f}, mean={preds.mean():.4f}")
                print(f"  💾 Saved to: {csv_path}")

            except Exception as e:
                print(f"  ❌ Prediction failed for {model_name}: {e}")

        print(f"\n🎉 Prediction generation completed!")
        print(f"📁 Output directory: {output_path}")

        return predictions

# Convenience functions for easy usage
def load_and_predict(test_data: pd.DataFrame, models_dir: str = "models", 
                    deployment_folder: str = "best_models") -> Dict[str, np.ndarray]:
    """
    Convenience function to load deployed models and generate predictions in one call

    Args:
        test_data: DataFrame with test features  
        models_dir: Base models directory
        deployment_folder: Deployment folder name

    Returns:
        Dictionary with model predictions
    """
    auto_model = AutoModel(models_dir, deployment_folder)
    auto_model.load_deployed_models()
    return auto_model.predict_all(test_data)
