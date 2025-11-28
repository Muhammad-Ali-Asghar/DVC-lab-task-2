"""
Feature Engineering Script for Zameen Dataset
"""
import os
import argparse
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def engineer_features(input_csv: str, output_dir: str, test_size: float, random_state: int):
    """Create features for model training"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"Shape: {df.shape}")
    
    # Target variable
    y = df['price'].values
    X_df = df.drop(columns=['price'])
    
    # Encode categorical columns
    categorical_cols = X_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X_df[col] = le.fit_transform(X_df[col].astype(str))
    
    X = X_df.values.astype(np.float64)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # Save arrays
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)
    print("Features saved!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_csv", type=str, default="data/prepared.csv")
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()
    
    params = load_params()
    engineer_features(
        args.in_csv, 
        args.out_dir,
        params['features']['test_size'],
        params['features']['random_state']
    )


if __name__ == "__main__":
    main()
