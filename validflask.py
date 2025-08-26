# import os
# import numpy as np
# import tensorflow as tf
# from flask import Flask, request, render_template_string
# from PIL import Image
# import cv2
# import logging

# logging.basicConfig(level=logging.INFO)

# # ---- Load Saved Models ----
# # Use the correct path to your saved models (h5 or SavedModel directory)
# densenet_model = tf.keras.models.load_model('densenet_best.h5', compile=False)
# lstm_model = tf.keras.models.load_model('lstm_best.h5', compile=False)

# # ---- Preprocessing Function ----
# def preprocess_image(image, size=224):
#     # Accepts a PIL Image or numpy array
#     if isinstance(image, Image.Image):
#         image = np.array(image)
#     if image.ndim == 2:  # Grayscale
#         image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
#     elif image.shape[2] == 1:  # Single channel
#         image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
#     elif image.shape[2] == 4:  # RGBA
#         image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
#     else:  # Already RGB
#         image = image
#     image = cv2.resize(image, (size, size))
#     image = image / 255.0
#     return image.astype(np.float32)

# # ---- Flask App ----
# flask_app = Flask(__name__)

# UPLOAD_HTML = """
# <!DOCTYPE html>
# <html>
# <head><title>Wrist Fracture Detection</title></head>
# <body>
#     <h1>Wrist Fracture Detection</h1>
#     <form method="post" enctype="multipart/form-data">
#         <input type="file" name="file" accept=".png,.jpg,.jpeg">
#         <input type="submit" value="Upload">
#     </form>
# </body>
# </html>
# """

# RESULT_HTML = """
# <!DOCTYPE html>
# <html>
# <head><title>Prediction Result</title></head>
# <body>
#     <h1>Prediction Result</h1>
#     <p>Prediction: {{ prediction }}</p>
#     <p>Confidence: {{ confidence }}</p>
#     <a href="/">Upload another image</a>
# </body>
# </html>
# """

# @flask_app.route('/', methods=['GET', 'POST'])
# def upload_file():
#     if request.method == 'POST':
#         if 'file' not in request.files:
#             return "No file uploaded", 400
#         file = request.files['file']
#         if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
#             return "Unsupported file format", 400
#         try:
#             image = Image.open(file)
#             image_np = preprocess_image(image)  # (224, 224, 3), float32
#             image_np = np.expand_dims(image_np, axis=0)  # (1, 224, 224, 3)

#             densenet_pred = densenet_model.predict(image_np, verbose=0)[0][0]
#             lstm_pred = lstm_model.predict(image_np, verbose=0)[0][0]
#             pred = 0.5 * densenet_pred + 0.5 * lstm_pred

#             return render_template_string(
#                 RESULT_HTML,
#                 prediction='Fracture' if pred > 0.5 else 'No Fracture',
#                 confidence=f"{pred:.2f}"
#             )
#         except Exception as e:
#             logging.error(f"Flask prediction error: {e}")
#             return f"Error processing image: {e}", 500
#     return render_template_string(UPLOAD_HTML)

# if __name__ == '__main__':
#     logging.info("Starting Flask app at http://localhost:5000")
#     flask_app.run(host='0.0.0.0', port=5000)




import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string, jsonify
from PIL import Image
import cv2
import logging
import base64
import io

logging.basicConfig(level=logging.INFO)

# ---- Load Saved Models ----
# Use the correct path to your saved models (h5 or SavedModel directory)
densenet_model = tf.keras.models.load_model('densenet_best.h5', compile=False)
lstm_model = tf.keras.models.load_model('lstm_best.h5', compile=False)

# ---- Preprocessing Function ----
def preprocess_image(image, size=224):
    # Accepts a PIL Image or numpy array
    if isinstance(image, Image.Image):
        image = np.array(image)
    if image.ndim == 2:  # Grayscale
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:  # Single channel
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:  # RGBA
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    else:  # Already RGB
        image = image
    image = cv2.resize(image, (size, size))
    image = image / 255.0
    return image.astype(np.float32)

# ---- Flask App ----
flask_app = Flask(__name__)

# Modern HTML Interface
MODERN_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Wrist Fracture Detection System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }

        .header {
            text-align: center;
            margin-bottom: 40px;
            color: white;
        }

        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }

        .main-panel {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
            margin-bottom: 30px;
        }

        .upload-section {
            padding: 40px;
            text-align: center;
            background: linear-gradient(45deg, #f8f9fa, #e9ecef);
        }

        .upload-zone {
            border: 3px dashed #007bff;
            border-radius: 15px;
            padding: 60px 20px;
            background: white;
            transition: all 0.3s ease;
            cursor: pointer;
            position: relative;
            overflow: hidden;
        }

        .upload-zone:hover {
            border-color: #0056b3;
            background: #f8f9ff;
            transform: translateY(-2px);
        }

        .upload-zone.dragover {
            border-color: #28a745;
            background: #f8fff8;
        }

        .upload-icon {
            font-size: 4em;
            color: #007bff;
            margin-bottom: 20px;
        }

        .upload-text {
            font-size: 1.3em;
            color: #666;
            margin-bottom: 15px;
        }

        .upload-subtext {
            color: #999;
            font-size: 0.9em;
        }

        .file-input {
            display: none;
        }

        .analysis-section {
            padding: 40px;
            background: #f8f9fa;
            display: none;
        }

        .analysis-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 30px;
            margin-bottom: 40px;
        }

        .step {
            background: white;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
        }

        .step:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,0.15);
        }

        .step-icon {
            font-size: 2.5em;
            margin-bottom: 15px;
            color: #007bff;
        }

        .step.active .step-icon {
            color: #28a745;
            animation: pulse 2s infinite;
        }

        .step.completed .step-icon {
            color: #28a745;
        }

        .step-title {
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 10px;
            color: #333;
        }

        .step-description {
            color: #666;
            font-size: 0.9em;
            line-height: 1.4;
        }

        .progress-bar {
            background: #e9ecef;
            height: 8px;
            border-radius: 4px;
            overflow: hidden;
            margin-bottom: 30px;
        }

        .progress-fill {
            background: linear-gradient(90deg, #007bff, #28a745);
            height: 100%;
            width: 0%;
            transition: width 0.5s ease;
        }

        .image-preview {
            max-width: 300px;
            max-height: 300px;
            border-radius: 10px;
            box-shadow: 0 10px 20px rgba(0,0,0,0.2);
            margin: 20px auto;
            display: none;
        }

        .results-section {
            padding: 40px;
            background: white;
            display: none;
        }

        .prediction-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .prediction-result {
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 10px;
        }

        .confidence-score {
            font-size: 1.2em;
            opacity: 0.9;
        }

        .model-results {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .model-card {
            background: white;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            border-left: 5px solid #007bff;
        }

        .model-name {
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
        }

        .model-confidence {
            font-size: 2em;
            font-weight: bold;
            color: #007bff;
            margin-bottom: 10px;
        }

        .model-prediction {
            color: #666;
            font-size: 1.1em;
        }

        .confidence-bar {
            background: #e9ecef;
            height: 10px;
            border-radius: 5px;
            overflow: hidden;
            margin-top: 15px;
        }

        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #007bff, #28a745);
            transition: width 1s ease;
        }

        .reset-button {
            background: linear-gradient(45deg, #007bff, #0056b3);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 25px;
            font-size: 1.1em;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 5px 15px rgba(0,123,255,0.3);
        }

        .reset-button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0,123,255,0.4);
        }

        .processing-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.8);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 1000;
        }

        .processing-content {
            background: white;
            padding: 40px;
            border-radius: 20px;
            text-align: center;
            box-shadow: 0 20px 40px rgba(0,0,0,0.3);
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #007bff;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }

        .footer {
            text-align: center;
            color: white;
            opacity: 0.8;
            margin-top: 40px;
        }

        .medical-disclaimer {
            background: #fff3cd;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            border-left: 5px solid #ffc107;
        }

        .medical-disclaimer h4 {
            margin-bottom: 10px;
            color: #856404;
        }

        .error-message {
            background: #f8d7da;
            color: #721c24;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            border-left: 5px solid #dc3545;
        }

        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .header h1 {
                font-size: 2em;
            }
            
            .upload-zone {
                padding: 40px 15px;
            }
            
            .analysis-steps {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>AI Wrist Fracture Detection System</h1>
            <p>Advanced machine learning technology for medical imaging analysis</p>
        </div>

        <div class="main-panel">
            <div class="upload-section" id="uploadSection">
                <div class="upload-zone" id="uploadZone">
                    <div class="upload-icon">📁</div>
                    <div class="upload-text">Drop your X-ray image here or click to browse</div>
                    <div class="upload-subtext">Supported formats: PNG, JPG, JPEG (Max 10MB)</div>
                    <input type="file" class="file-input" id="fileInput" accept=".png,.jpg,.jpeg">
                </div>
                <img id="imagePreview" class="image-preview" alt="Preview">
                <div id="errorMessage" class="error-message" style="display: none;"></div>
            </div>

            <div class="analysis-section" id="analysisSection">
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                
                <div class="analysis-steps">
                    <div class="step" id="step1">
                        <div class="step-icon">🔍</div>
                        <div class="step-title">Image Processing</div>
                        <div class="step-description">Preprocessing and normalizing the X-ray image for analysis</div>
                    </div>
                    
                    <div class="step" id="step2">
                        <div class="step-icon">🧠</div>
                        <div class="step-title">DenseNet Analysis</div>
                        <div class="step-description">Deep convolutional neural network analyzing bone structure</div>
                    </div>
                    
                    <div class="step" id="step3">
                        <div class="step-icon">🔄</div>
                        <div class="step-title">LSTM Processing</div>
                        <div class="step-description">Sequential pattern recognition for fracture detection</div>
                    </div>
                    
                    <div class="step" id="step4">
                        <div class="step-title">Ensemble Prediction</div>
                        <div class="step-description">Combining multiple AI models for accurate diagnosis</div>
                    </div>
                </div>
            </div>

            <div class="results-section" id="resultsSection">
                <div class="prediction-card">
                    <div class="prediction-result" id="finalPrediction">No Fracture Detected</div>
                    <div class="confidence-score" id="finalConfidence">Confidence: 85%</div>
                </div>

                <div class="model-results">
                    <div class="model-card">
                        <div class="model-name">🧠 DenseNet Model</div>
                        <div class="model-confidence" id="densenetScore">0.42</div>
                        <div class="model-prediction" id="densenetPrediction">No Fracture</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" id="densenetBar"></div>
                        </div>
                    </div>
                    
                    <div class="model-card">
                        <div class="model-name">🔄 LSTM Model</div>
                        <div class="model-confidence" id="lstmScore">0.38</div>
                        <div class="model-prediction" id="lstmPrediction">No Fracture</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" id="lstmBar"></div>
                        </div>
                    </div>
                </div>

                <div style="text-align: center;">
                    <button class="reset-button" onclick="resetAnalysis()">Analyze Another Image</button>
                </div>
            </div>
        </div>
    </div>

    <div class="processing-overlay" id="processingOverlay">
        <div class="processing-content">
            <div class="spinner"></div>
            <h3>Analyzing X-ray Image...</h3>
            <p>AI models are processing your image</p>
        </div>
    </div>

    <script>
        const uploadZone = document.getElementById('uploadZone');
        const fileInput = document.getElementById('fileInput');
        const imagePreview = document.getElementById('imagePreview');
        const uploadSection = document.getElementById('uploadSection');
        const analysisSection = document.getElementById('analysisSection');
        const resultsSection = document.getElementById('resultsSection');
        const processingOverlay = document.getElementById('processingOverlay');
        const progressFill = document.getElementById('progressFill');
        const errorMessage = document.getElementById('errorMessage');

        // File upload handling
        uploadZone.addEventListener('click', () => fileInput.click());
        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        });
        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('dragover');
        });
        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            if (!file.type.match('image.*')) {
                showError('Please select a valid image file');
                return;
            }

            if (file.size > 10 * 1024 * 1024) { // 10MB limit
                showError('File size too large. Please select an image under 10MB.');
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                errorMessage.style.display = 'none';
                
                // Start analysis after a brief delay
                setTimeout(() => {
                    startAnalysis(file);
                }, 1000);
            };
            reader.readAsDataURL(file);
        }

        function showError(message) {
            errorMessage.textContent = message;
            errorMessage.style.display = 'block';
            imagePreview.style.display = 'none';
        }

        function startAnalysis(file) {
            // Hide upload section and show analysis
            uploadSection.style.display = 'none';
            analysisSection.style.display = 'block';
            processingOverlay.style.display = 'flex';

            // Start the visual analysis simulation
            simulateAnalysis();

            // Upload file to Flask backend
            uploadToBackend(file);
        }

        function simulateAnalysis() {
            const steps = ['step1', 'step2', 'step3', 'step4'];
            let currentStep = 0;
            const stepDuration = 1000; // 1 second per step

            function processStep() {
                if (currentStep > 0) {
                    // Mark previous step as completed
                    const prevStep = document.getElementById(steps[currentStep - 1]);
                    prevStep.classList.remove('active');
                    prevStep.classList.add('completed');
                }

                if (currentStep < steps.length) {
                    // Mark current step as active
                    const step = document.getElementById(steps[currentStep]);
                    step.classList.add('active');
                    
                    // Update progress bar
                    const progress = ((currentStep + 1) / steps.length) * 100;
                    progressFill.style.width = progress + '%';
                    
                    currentStep++;
                    setTimeout(processStep, stepDuration);
                }
            }

            processStep();
        }

        function uploadToBackend(file) {
            const formData = new FormData();
            formData.append('file', file);

            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    // Wait for animation to complete
                    setTimeout(() => {
                        showResults(data);
                    }, 4500); // 4.5 seconds to complete all steps
                } else {
                    processingOverlay.style.display = 'none';
                    showError(data.error || 'An error occurred during analysis');
                    resetToUpload();
                }
            })
            .catch(error => {
                processingOverlay.style.display = 'none';
                showError('Network error. Please try again.');
                resetToUpload();
            });
        }

        function showResults(data) {
            processingOverlay.style.display = 'none';
            
            // Update results display
            const prediction = data.prediction;
            const ensembleScore = data.ensemble_score;
            const densenetScore = data.densenet_score;
            const lstmScore = data.lstm_score;
            
            document.getElementById('finalPrediction').textContent = prediction;
            document.getElementById('finalConfidence').textContent = `Confidence: ${Math.round(ensembleScore * 100)}%`;
            
            document.getElementById('densenetScore').textContent = densenetScore.toFixed(2);
            document.getElementById('densenetPrediction').textContent = densenetScore > 0.5 ? 'Fracture' : 'No Fracture';
            document.getElementById('densenetBar').style.width = (densenetScore * 100) + '%';
            
            document.getElementById('lstmScore').textContent = lstmScore.toFixed(2);
            document.getElementById('lstmPrediction').textContent = lstmScore > 0.5 ? 'Fracture' : 'No Fracture';
            document.getElementById('lstmBar').style.width = (lstmScore * 100) + '%';

            // Update prediction card color based on result
            const predictionCard = document.querySelector('.prediction-card');
            if (ensembleScore > 0.5) {
                predictionCard.style.background = 'linear-gradient(135deg, #dc3545 0%, #c82333 100%)';
            } else {
                predictionCard.style.background = 'linear-gradient(135deg, #28a745 0%, #20c997 100%)';
            }

            // Hide analysis section and show results
            analysisSection.style.display = 'none';
            resultsSection.style.display = 'block';
        }

        function resetToUpload() {
            uploadSection.style.display = 'block';
            analysisSection.style.display = 'none';
            resultsSection.style.display = 'none';
        }

        function resetAnalysis() {
            // Reset all sections
            uploadSection.style.display = 'block';
            analysisSection.style.display = 'none';
            resultsSection.style.display = 'none';
            
            // Reset image preview
            imagePreview.style.display = 'none';
            imagePreview.src = '';
            
            // Reset file input
            fileInput.value = '';
            
            // Reset progress and steps
            progressFill.style.width = '0%';
            document.querySelectorAll('.step').forEach(step => {
                step.classList.remove('active', 'completed');
            });
            
            // Hide error message
            errorMessage.style.display = 'none';
        }

        // Add some interactive effects
        document.addEventListener('DOMContentLoaded', () => {
            // Animate elements on load
            const elements = document.querySelectorAll('.main-panel, .header');
            elements.forEach((el, index) => {
                el.style.opacity = '0';
                el.style.transform = 'translateY(20px)';
                setTimeout(() => {
                    el.style.transition = 'all 0.6s ease';
                    el.style.opacity = '1';
                    el.style.transform = 'translateY(0)';
                }, index * 200);
            });
        });
    </script>
</body>
</html>
"""

@flask_app.route('/')
def index():
    return render_template_string(MODERN_HTML)

@flask_app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            return jsonify({'success': False, 'error': 'Unsupported file format'})
        
        # Process the image
        image = Image.open(file)
        image_np = preprocess_image(image)  # (224, 224, 3), float32
        image_np = np.expand_dims(image_np, axis=0)  # (1, 224, 224, 3)

        # Get predictions from both models
        densenet_pred = densenet_model.predict(image_np, verbose=0)[0][0]
        lstm_pred = lstm_model.predict(image_np, verbose=0)[0][0]
        ensemble_pred = 0.5 * densenet_pred + 0.5 * lstm_pred

        # Determine prediction
        prediction = 'Fracture Detected' if ensemble_pred > 0.5 else 'No Fracture Detected'

        return jsonify({
            'success': True,
            'prediction': prediction,
            'ensemble_score': float(ensemble_pred),
            'densenet_score': float(densenet_pred),
            'lstm_score': float(lstm_pred)
        })

    except Exception as e:
        logging.error(f"Flask prediction error: {e}")
        return jsonify({'success': False, 'error': f'Error processing image: {str(e)}'})

if __name__ == '__main__':
    logging.info("Starting Flask app at http://localhost:5000")
    flask_app.run(host='0.0.0.0', port=5000, debug=True)