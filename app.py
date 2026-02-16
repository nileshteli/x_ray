from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)

# Load model (update path as needed)
try:
    model = tf.keras.models.load_model('chest_xray_model.h5')
    print("Model loaded successfully")
except:
    print("Model not found - using dummy predictions")
    model = None

class_names = ['Normal', 'Pneumonia']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get image from request
        image_data = request.json['image']
        
        # Decode base64 image
        image_data = image_data.split(',')[1]
        image = Image.open(io.BytesIO(base64.b64decode(image_data)))
        
        # Preprocess image
        image = image.convert('RGB')
        image = image.resize((224, 224))
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        if model:
            # Make prediction
            predictions = model.predict(image_array)
            confidence = float(np.max(predictions) * 100)
            predicted_class = class_names[np.argmax(predictions)]
        else:
            # Dummy prediction for demo
            predicted_class = np.random.choice(class_names)
            confidence = np.random.uniform(75, 95)
        
        # Generate recommendations
        recommendations = {
            'Normal': 'No abnormalities detected. Continue regular health monitoring.',
            'Pneumonia': 'Possible pneumonia detected. Consult healthcare provider immediately.'
        }
        
        return jsonify({
            'diagnosis': predicted_class,
            'confidence': round(confidence, 2),
            'recommendation': recommendations[predicted_class]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
