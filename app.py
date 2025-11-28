"""
Flask Web Application for House Price Prediction
"""
import os
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Load model
model = None

def load_model():
    global model
    if os.path.exists("models/model.pkl"):
        model = joblib.load("models/model.pkl")
        print("Model loaded!")
    else:
        print("Model not found. Run 'dvc repro' first.")

# HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pakistan House Price Predictor</title>
    <style>
        body { font-family: Arial; max-width: 600px; margin: 50px auto; padding: 20px; }
        h1 { color: #333; }
        .form-group { margin: 15px 0; }
        label { display: block; margin-bottom: 5px; font-weight: bold; }
        input, select { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }
        button { background: #4CAF50; color: white; padding: 15px 30px; border: none; border-radius: 5px; cursor: pointer; width: 100%; }
        button:hover { background: #45a049; }
        .result { margin-top: 20px; padding: 20px; background: #e8f5e9; border-radius: 5px; text-align: center; }
        .price { font-size: 24px; color: #2e7d32; font-weight: bold; }
    </style>
</head>
<body>
    <h1>🏠 Pakistan House Price Predictor</h1>
    <form id="predForm">
        <div class="form-group">
            <label>Property Type</label>
            <select name="property_type" required>
                <option value="0">House</option>
                <option value="1">Flat</option>
                <option value="2">Upper Portion</option>
                <option value="3">Lower Portion</option>
                <option value="4">Penthouse</option>
                <option value="5">Farm House</option>
            </select>
        </div>
        <div class="form-group">
            <label>City</label>
            <select name="city" required>
                <option value="0">Islamabad</option>
                <option value="1">Lahore</option>
                <option value="2">Karachi</option>
                <option value="3">Rawalpindi</option>
                <option value="4">Faisalabad</option>
            </select>
        </div>
        <div class="form-group">
            <label>Bedrooms</label>
            <input type="number" name="bedrooms" value="3" min="0" max="20" required>
        </div>
        <div class="form-group">
            <label>Bathrooms</label>
            <input type="number" name="baths" value="2" min="0" max="20" required>
        </div>
        <div class="form-group">
            <label>Area Size (Marla)</label>
            <input type="number" name="area_size" value="10" step="0.1" min="0" required>
        </div>
        <button type="submit">Predict Price</button>
    </form>
    <div id="result" class="result" style="display:none;">
        <p>Estimated Price:</p>
        <p class="price" id="price"></p>
    </div>
    <script>
        document.getElementById('predForm').onsubmit = async (e) => {
            e.preventDefault();
            const form = new FormData(e.target);
            const data = Object.fromEntries(form);
            const res = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(data)
            });
            const result = await res.json();
            document.getElementById('price').textContent = 'PKR ' + result.price.toLocaleString();
            document.getElementById('result').style.display = 'block';
        };
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    data = request.json
    # Features: property_type, city, baths, bedrooms, Area Size
    features = np.array([[
        float(data['property_type']),
        float(data['city']),
        float(data['baths']),
        float(data['bedrooms']),
        float(data['area_size'])
    ]])
    
    prediction = model.predict(features)[0]
    return jsonify({"price": round(prediction, 0)})

@app.route('/health')
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
