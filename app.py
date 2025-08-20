from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import requests
import os
import re
from flask_cors import CORS
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Store the latest sensor data
latest_sensor_data = {}
last_sensor_update = None

# Load ML model pipeline if available
try:
    model = joblib.load("model.pkl")
    model_available = True
    print("ML model loaded successfully")
except Exception as e:
    model_available = False
    print(f"ML model not found. Using AI as fallback. Error: {str(e)}")

# AI API Configuration
AI_API_KEY = os.environ.get('AI_API_KEY', 'AIzaSyCuRpj7gFtp05T2npjSj54hGcoBVC9PAAM')
AI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={AI_API_KEY}"

# Plant stage moisture requirements (%)
PLANT_STAGE_MOISTURE = {
    "seedling": {"min": 60, "max": 80},
    "vegetative": {"min": 70, "max": 85},
    "flowering": {"min": 75, "max": 90},
    "fruiting": {"min": 80, "max": 95},
    "mature": {"min": 70, "max": 85}
}

# Helper: Call AI API
def call_ai(prompt_text):
    headers = {
        "Content-Type": "application/json"
    }
    payload = {
        "contents": [{
            "parts": [{
                "text": prompt_text
            }]
        }],
        "generationConfig": {
            "maxOutputTokens": 300,
            "temperature": 0.7
        }
    }
    
    try:
        response = requests.post(AI_URL, json=payload, headers=headers, timeout=30)
        if response.status_code == 200:
            result = response.json()
            try:
                return result["candidates"][0]["content"]["parts"][0]["text"]
            except:
                return "AI response format unexpected."
        else:
            return f"Error {response.status_code}: {response.text}"
    except Exception as e:
        return f"Error calling AI API: {str(e)}"

# Helper: Format AI response into categorized suggestions
def format_ai_response(response):
    # Remove markdown formatting
    response = re.sub(r'\\|\*|_|', '', response)
    
    # Categorize suggestions
    categories = {
        "water_amount": [],
        "irrigation_timing": [],
        "soil_management": [],
        "precautions": [],
        "additional_considerations": []
    }
    
    lines = response.split('\n')
    current_category = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check for category indicators
        if "water" in line.lower() and "amount" in line.lower():
            current_category = "water_amount"
        elif "irrigation" in line.lower() and "timing" in line.lower():
            current_category = "irrigation_timing"
        elif "soil" in line.lower() and "management" in line.lower():
            current_category = "soil_management"
        elif "precaution" in line.lower():
            current_category = "precautions"
        elif "consideration" in line.lower():
            current_category = "additional_considerations"
        
        # Add to current category if we have one and line is meaningful
        if current_category and len(line) > 10 and not line.startswith(('#', '>', '```')):
            # Shorten if too long
            if len(line) > 120:
                line = line[:117] + '...'
            categories[current_category].append(line)
    
    return categories

# Helper: Analyze moisture level based on plant stage
def analyze_moisture_level(moisture_level, plant_stage, rain_forecast, temperature, humidity):
    """Analyze if the current moisture level is adequate for the plant stage"""
    if plant_stage.lower() not in PLANT_STAGE_MOISTURE:
        return "Unknown plant stage", 0
    
    stage_requirements = PLANT_STAGE_MOISTURE[plant_stage.lower()]
    required_min = stage_requirements["min"]
    required_max = stage_requirements["max"]
    
    # Adjust for rain forecast
    rain_adjustment = 0.8 if str(rain_forecast).lower() in ["yes", "true", "1"] else 1.0
    
    # Adjust for temperature (higher temp = more water needed)
    temp_adjustment = 1.0
    if temperature > 30:
        temp_adjustment = 1.2  # 20% more water if temperature is high
    elif temperature < 15:
        temp_adjustment = 0.8  # 20% less water if temperature is low
    
    # Adjust for humidity (higher humidity = less water needed)
    humidity_adjustment = 1.0
    if humidity > 70:
        humidity_adjustment = 0.8  # 20% less water if humidity is high
    elif humidity < 30:
        humidity_adjustment = 1.2  # 20% more water if humidity is low
    
    # Combine all adjustments
    total_adjustment = rain_adjustment * temp_adjustment * humidity_adjustment
    
    adjusted_min = required_min * total_adjustment
    adjusted_max = required_max * total_adjustment
    
    if moisture_level < adjusted_min:
        deficit = adjusted_min - moisture_level
        return f"Low soil moisture for {plant_stage} stage. Needs additional irrigation.", deficit
    elif moisture_level > adjusted_max:
        excess = moisture_level - adjusted_max
        return f"Moisture level adequate for {plant_stage} stage. Reduce irrigation.", -excess
    else:
        return f"Moisture level optimal for {plant_stage} stage. Maintain current irrigation.", 0

@app.route("/")
def home():
    # Auto-fill form with latest sensor data if available
    return render_template("index.html", sensor_data=latest_sensor_data)

@app.route("/predict-water", methods=["POST"])
def predict_water():
    data = request.json
    
    # If no data is provided, try to use the latest sensor data
    if not data or all(value is None or value == '' for key, value in data.items() if key != 'timestamp'):
        data = latest_sensor_data.copy()
        # Remove timestamp as it's not needed for prediction
        if 'timestamp' in data:
            del data['timestamp']
    
    # Handle empty fields from JSON requests
    crop_name = data.get("crop_name", "")
    soil_type = data.get("soil_type", "")
    plant_stage = data.get("plant_stage", "")
    other_conditions = data.get("other_conditions", "Normal")
    
    # Handle moisture_level with default if empty
    try:
        moisture_level = float(data.get("moisture_level", 50))
    except (ValueError, TypeError):
        moisture_level = 50  # Default value
    
    # Handle rain_forecast with default if empty
    rain_forecast = data.get("rain_forecast", "No")
    if not rain_forecast or rain_forecast == "":
        rain_forecast = "No"
    
    # Handle temperature with default if empty
    try:
        temperature = float(data.get("temperature", 25))
    except (ValueError, TypeError):
        temperature = 25  # Default value
    
    # Handle humidity with default if empty
    try:
        humidity = float(data.get("humidity", 50))
    except (ValueError, TypeError):
        humidity = 50  # Default value

    # Check for required fields
    if not crop_name or not soil_type or not plant_stage:
        return jsonify({"error": "Missing required fields: crop_name, soil_type, or plant_stage"}), 400

    # Analyze moisture level based on plant stage
    moisture_analysis, water_deficit = analyze_moisture_level(
        moisture_level, 
        plant_stage, 
        rain_forecast,
        temperature,
        humidity
    )

    # Try ML model prediction first if available
    if model_available:
        try:
            # Create input DataFrame with expected feature names
            input_df = pd.DataFrame([{
                "CROP": crop_name,
                "SOIL": soil_type,
                "MOISTURE_LEVEL": moisture_level,
                "RAIN_FORECAST": 1 if str(rain_forecast).lower() in ["yes", "true", "1"] else 0,
                "PLANT_STAGE": plant_stage,
                "OTHER_CONDITIONS": other_conditions,
                "TEMPERATURE": temperature,
                "HUMIDITY": humidity
            }])
            
            predicted_water = model.predict(input_df)[0]
            response = {
                "source": "ML model",
                "predicted_water_ml": round(float(predicted_water), 2),
                "water_deficit": round(water_deficit, 2),
                "moisture_analysis": moisture_analysis,
                "extra_info": "Prediction based on trained ML model"
            }
            return jsonify(response)
        except Exception as e:
            print(f"ML model prediction failed: {str(e)}")
    
    # Fallback to AI if ML model fails or is not available
    prompt = f"""
    As an agricultural expert, provide specific irrigation recommendations for:
    Crop: {crop_name}
    Soil Type: {soil_type}
    Plant Stage: {plant_stage}
    Current Soil Moisture: {moisture_level}%
    Temperature: {temperature}°C
    Humidity: {humidity}%
    Rain Expected: {rain_forecast}
    Conditions: {other_conditions}

    Provide recommendations in these categories:
    1. Water Amount: Exact water amount in mL (be specific)
    2. Irrigation Timing: Best time to irrigate
    3. Soil Management: Tips for soil management
    4. Precautions: Important precautions to take
    5. Additional Considerations: Other important factors

    Keep each suggestion short and practical (max 15 words each).
    """
    
    ai_answer = call_ai(prompt)
    categorized_suggestions = format_ai_response(ai_answer)
    
    # Extract water amount from AI response if possible
    water_amount_ml = 0
    for suggestion in categorized_suggestions["water_amount"]:
        if "ml" in suggestion.lower() or "milliliter" in suggestion.lower():
            # Try to extract numeric value
            numbers = re.findall(r'\d+', suggestion)
            if numbers:
                water_amount_ml = int(numbers[0])
                break
    
    response = {
        "source": "AI Analysis",
        "predicted_water_ml": water_amount_ml,
        "categorized_suggestions": categorized_suggestions,
        "water_deficit": round(water_deficit, 2),
        "moisture_analysis": moisture_analysis
    }

    return jsonify(response)

# API endpoint to receive sensor data (partial updates allowed)
@app.route("/sensor-data", methods=["POST"])
def receive_sensor_data():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No data provided"}), 400
            
        print(f"Received sensor data: {data}")
        
        # Store the received data
        global latest_sensor_data, last_sensor_update
        latest_sensor_data = {**latest_sensor_data, **data, "timestamp": datetime.now().isoformat()}
        last_sensor_update = datetime.now()
        
        # Return the received data to be used by the frontend
        return jsonify({
            "status": "success", 
            "message": "Sensor data received",
            "received_data": latest_sensor_data,
            "timestamp": last_sensor_update.isoformat()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# API endpoint to get latest sensor data
@app.route("/latest-sensor-data", methods=["GET"])
def get_latest_sensor_data():
    return jsonify({
        "sensor_data": latest_sensor_data,
        "last_update": last_sensor_update.isoformat() if last_sensor_update else None
    })

# Health check endpoint for Render
@app.route("/health")
def health_check():
    return jsonify({"status": "healthy", "message": "Server is running"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)