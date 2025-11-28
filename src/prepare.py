"""
Data Preparation Script for Zameen Pakistan House Price Dataset
"""
import os
import argparse
import pandas as pd


def prepare_data(input_path: str, output_dir: str):
    """Prepare and clean the dataset"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    print(f"Original shape: {df.shape}")
    
    # Keep only relevant columns for price prediction
    cols_to_keep = ['price', 'property_type', 'city', 'baths', 'bedrooms', 'Area Size', 'purpose']
    df = df[cols_to_keep].copy()
    
    # Remove rows with missing values
    df = df.dropna()
    
    # Filter only "For Sale" properties and reasonable prices
    df = df[df['purpose'] == 'For Sale']
    df = df[df['price'] > 0]
    df = df[df['price'] < 1e9]  # Remove outliers
    
    # Drop purpose column after filtering
    df = df.drop(columns=['purpose'])
    
    print(f"Cleaned shape: {df.shape}")
    
    output_path = os.path.join(output_dir, "prepared.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/zameen-updated.csv")
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()
    
    prepare_data(args.input, args.out_dir)


if __name__ == "__main__":
    main()
