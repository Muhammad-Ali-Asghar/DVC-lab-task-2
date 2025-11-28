# Pakistan House Price Prediction - MLOps Project

A complete MLOps pipeline for predicting house prices in Pakistan using DVC for data versioning, Git for code versioning, and Flask for model deployment.

## 📁 Project Structure

```
task_2/
├── data/                      # Data directory (tracked by DVC)
│   └── pakistan_house_prices.csv
├── src/                       # Source code
│   ├── prepare.py            # Data preparation
│   ├── features.py           # Feature engineering
│   ├── train.py              # Model training
│   └── evaluate.py           # Model evaluation
├── models/                    # Trained models (tracked by DVC)
├── metrics/                   # Evaluation metrics
├── app.py                     # Flask web application
├── params.yaml               # Pipeline parameters
├── dvc.yaml                  # DVC pipeline definition
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <your-github-repo-url>
cd task_2
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Initialize Git and DVC

```bash
# Initialize Git (if not already done)
git init

# Initialize DVC
dvc init

# Configure DVC remote storage (choose one)
# Option A: Local storage
dvc remote add -d myremote /path/to/local/storage

# Option B: Google Drive
dvc remote add -d gdrive gdrive://<folder-id>

# Option C: AWS S3
dvc remote add -d s3remote s3://mybucket/dvcstore
```

### 4. Download the Dataset

Download the Pakistan House Price Dataset from Kaggle:
- URL: https://www.kaggle.com/datasets/huzzefakhan/pakistan-house-price-prediction

Place it in the `data/` directory:
```bash
mkdir -p data
# Move downloaded file to data/pakistan_house_prices.csv
```

### 5. Track Data with DVC

```bash
# Add data to DVC tracking
dvc add data/pakistan_house_prices.csv

# Add to Git
git add data/pakistan_house_prices.csv.dvc data/.gitignore
git commit -m "Add raw data with DVC tracking"
```

## 🔄 Running the Pipeline

### Run Complete Pipeline

```bash
# Run all stages
dvc repro

# Check pipeline status
dvc status
```

### Run Individual Stages

```bash
# Run specific stage
dvc repro prepare
dvc repro features
dvc repro train
dvc repro evaluate
```

### View Metrics

```bash
# Show metrics
dvc metrics show

# Compare metrics across experiments
dvc metrics diff
```

## 🌐 Deploy with Flask

### Run the Flask Server

```bash
python app.py
```

The web interface will be available at: http://localhost:5000

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict_batch` | POST | Batch predictions |
| `/model_info` | GET | Model information |

### Example API Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2,
    "area": 1500,
    "location": "Lahore",
    "property_type": "House",
    "purpose": "For Sale"
  }'
```

## 📊 Parameters Configuration

Edit `params.yaml` to modify:

```yaml
prepare:
  random_seed: 42

features:
  test_size: 0.2
  random_state: 42

train:
  model_type: "RandomForestRegressor"
  n_estimators: 100
  max_depth: 10
  random_state: 42

evaluate:
  metrics:
    - rmse
    - mae
    - r2
```

## 🔄 Version Control Workflow

### Save Experiment

```bash
# After running pipeline
git add .
git commit -m "Experiment: <description>"

# Push data and models to DVC remote
dvc push

# Push code to GitHub
git push origin main
```

### Reproduce Experiment

```bash
# Pull data from DVC remote
dvc pull

# Run pipeline
dvc repro
```

### Switch Between Experiments

```bash
# Checkout specific version
git checkout <commit-hash>
dvc checkout

# Run pipeline with that version's params
dvc repro
```

## 📈 Experiment Tracking

```bash
# View experiment history
dvc exp show

# Run new experiment with different params
dvc exp run -S train.n_estimators=200

# Compare experiments
dvc exp diff
```

## 🚀 Push to GitHub

```bash
# Add all files
git add .
git commit -m "Complete MLOps pipeline with DVC and Flask"

# Push to GitHub
git push origin main

# Push DVC tracked files
dvc push
```

## 📝 License

MIT License

## 👥 Contributors

- Your Name
