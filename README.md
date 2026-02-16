# AI X-Ray Analyzer - Professional Medical Imaging Platform

A modern, interactive web application for chest X-ray analysis using deep learning technology.

## Features

- **Professional UI/UX**: Modern, responsive design with smooth animations
- **Drag & Drop Upload**: Easy image upload with visual feedback
- **Real-time Analysis**: AI-powered chest X-ray analysis
- **Interactive Results**: Visual confidence indicators and recommendations
- **Mobile Responsive**: Works seamlessly on all devices
- **Medical Grade**: Designed for healthcare professionals

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   python app.py
   ```
   Or use the startup script:
   ```bash
   ./start.sh
   ```

3. **Access the Application**:
   Open your browser and go to `http://localhost:5000`

## Usage

1. Upload a chest X-ray image (JPG, PNG, or DICOM)
2. Click "Analyze X-Ray" to process the image
3. View the AI analysis results with confidence scores
4. Follow the provided medical recommendations

## Model Integration

To use your trained model:
1. Place your model file as `chest_xray_model.h5` in the project directory
2. Update the `class_names` in `app.py` if needed
3. Restart the application

## Technical Stack

- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Backend**: Flask (Python)
- **AI/ML**: TensorFlow/Keras
- **Image Processing**: PIL (Pillow)

## Browser Support

- Chrome 60+
- Firefox 55+
- Safari 12+
- Edge 79+

## Security & Compliance

- HIPAA compliant design considerations
- Secure image processing
- No data persistence by default
- Client-side image preview only

## Disclaimer

This tool is for educational and research purposes. Always consult with qualified healthcare professionals for medical diagnosis and treatment decisions.
# x_ray
