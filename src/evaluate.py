"""
Model Evaluation Script
"""
import os
import argparse
import json
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_model(data_dir: str, model_path: str, output_path: str):
    """Evaluate the trained model"""
    # Load test data
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    print(f"Test data: {X_test.shape}")
    
    # Load model and predict
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2_score": float(r2_score(y_test, y_pred))
    }
    
    print(f"RMSE: {metrics['rmse']:,.0f}")
    print(f"MAE: {metrics['mae']:,.0f}")
    print(f"R2: {metrics['r2_score']:.4f}")
    
    # Save metrics
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--model", type=str, default="models/model.pkl")
    parser.add_argument("--out", type=str, default="metrics/eval.json")
    args = parser.parse_args()
    
    evaluate_model(args.data_dir, args.model, args.out)


if __name__ == "__main__":
    main()
