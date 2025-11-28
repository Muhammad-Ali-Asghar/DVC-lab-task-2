"""
Model Training Script
"""
import os
import argparse
import numpy as np
import yaml
import joblib
from sklearn.ensemble import RandomForestRegressor


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def train_model(data_dir: str, model_output: str):
    """Train the model"""
    params = load_params()['train']
    
    # Load data
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    print(f"Training data: {X_train.shape}")
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        random_state=params['random_state'],
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Save model
    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(model, model_output)
    print(f"Model saved to {model_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--model_out", type=str, default="models/model.pkl")
    args = parser.parse_args()
    
    train_model(args.data_dir, args.model_out)


if __name__ == "__main__":
    main()
