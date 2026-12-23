
import pickle
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load the saved model pipeline
with open('diabetes_logistic_regression_model.pkl', 'rb') as file:
    model_pipeline = pickle.load(file)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from the request
        data = request.get_json(force=True)
        
        # Convert data into a pandas DataFrame (handles scaling and encoding automatically in the pipeline)
        input_df = pd.DataFrame([data])
        
        # Get model prediction and probability
        prediction = int(model_pipeline.predict(input_df)[0])
        probability = float(model_pipeline.predict_proba(input_df)[0][1])
        
        # Map result
        result = "Diabetes Positive" if prediction == 1 else "Diabetes Negative"
        
        return jsonify({
            'prediction': prediction,
            'result': result,
            'diabetes_probability': round(probability, 4)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
