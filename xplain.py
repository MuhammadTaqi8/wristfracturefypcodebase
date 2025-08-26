import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string, jsonify
from PIL import Image
import cv2
import logging
import base64
import io
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tensorflow.keras.models import Model

logging.basicConfig(level=logging.INFO)

# ---- Load Saved Models ----
densenet_model = tf.keras.models.load_model('densenet_best.h5', compile=False)
lstm_model = tf.keras.models.load_model('lstm_best.h5', compile=False)

# ---- GradCAM Implementation ----
class GradCAM:
    def __init__(self, model, layer_name=None):
        self.model = model
        self.layer_name = layer_name
        
        # If no layer specified, find the last convolutional layer
        if layer_name is None:
            for layer in reversed(model.layers):
                if len(layer.output_shape) == 4:  # 4D tensor (batch, height, width, channels)
                    self.layer_name = layer.name
                    break
        
        # Create a model that maps the input image to the activations of the target layer
        # and the output predictions
        self.grad_model = Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(self.layer_name).output, model.output]
        )
    
    def generate_heatmap(self, image, class_idx=None):
        """
        Generate GradCAM heatmap for the given image
        
        Args:
            image: Input image (batch_size, height, width, channels)
            class_idx: Target class index (if None, uses predicted class)
        
        Returns:
            heatmap: GradCAM heatmap
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Record operations for automatic differentiation
        with tf.GradientTape() as tape:
            # Get the activations of the target layer and the model predictions
            conv_outputs, predictions = self.grad_model(image)
            
            # If class_idx is None, use the top predicted class
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            # Extract the prediction for the target class
            class_output = predictions[:, class_idx]
        
        # Compute gradients of the class output with respect to the feature map
        grads = tape.gradient(class_output, conv_outputs)
        
        # Global average pooling of the gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the feature maps by the gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize the heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.6, colormap=cv2.COLORMAP_JET):
        """
        Overlay the heatmap on the original image
        
        Args:
            heatmap: GradCAM heatmap
            original_image: Original input image
            alpha: Transparency for overlay
            colormap: OpenCV colormap
        
        Returns:
            overlayed_image: Image with heatmap overlay
        """
        # Resize heatmap to match original image
        if len(original_image.shape) == 4:
            original_image = original_image[0]
        
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Ensure original image is in the right format
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay heatmap on original image
        overlayed = cv2.addWeighted(original_image, 1-alpha, heatmap_colored, alpha, 0)
        
        return overlayed

def find_best_conv_layer(model, model_name="model"):
    """Find the best convolutional layer for GradCAM visualization"""
    conv_layers = []
    for i, layer in enumerate(model.layers):
        if len(layer.output_shape) == 4 and 'conv' in layer.name.lower():
            conv_layers.append((layer.name, i))
    
    if conv_layers:
        # Return the last convolutional layer
        best_layer = conv_layers[-1][0]
        logging.info(f"Using layer '{best_layer}' for {model_name} GradCAM")
        return best_layer
    else:
        # Fallback to last layer with 4D output
        for layer in reversed(model.layers):
            if len(layer.output_shape) == 4:
                logging.info(f"Using layer '{layer.name}' for {model_name} GradCAM")
                return layer.name
        
        logging.warning(f"No suitable layer found for {model_name} GradCAM")
        return None

def image_to_base64(image):
    """Convert image array to base64 string for web display"""
    # Ensure image is uint8
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(image)
    
    # Save to bytes
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    
    # Encode to base64
    base64_str = base64.b64encode(buffer.getvalue()).decode()
    
    return f"data:image/png;base64,{base64_str}"

# ---- Initialize GradCAM for both models ----
densenet_gradcam = None
lstm_gradcam = None

try:
    densenet_layer = find_best_conv_layer(densenet_model, "DenseNet")
    if densenet_layer:
        densenet_gradcam = GradCAM(densenet_model, densenet_layer)
        logging.info("DenseNet GradCAM initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize DenseNet GradCAM: {e}")

try:
    lstm_layer = find_best_conv_layer(lstm_model, "LSTM")
    if lstm_layer:
        lstm_gradcam = GradCAM(lstm_model, lstm_layer)
        logging.info("LSTM GradCAM initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize LSTM GradCAM: {e}")

# ---- Preprocessing Function ----
def preprocess_image(image, size=224):
    """Preprocess image for model input"""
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

# Enhanced HTML Interface with GradCAM visualization
ENHANCED_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Wrist Fracture Detection with Explainability</title>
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
            max-width: 1400px;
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

        .explanation-section {
            margin-top: 40px;
            padding: 30px;
            background: #f8f9fa;
            border-radius: 15px;
        }

        .explanation-title {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 20px;
            text-align: center;
            color: #333;
        }

        .gradcam-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 30px;
            margin-bottom: 30px;
        }

        .gradcam-card {
            background: white;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            text-align: center;
        }

        .gradcam-title {
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
        }

        .gradcam-image {
            max-width: 100%;
            border-radius: 10px;
            margin-bottom: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }

        .gradcam-description {
            color: #666;
            font-size: 0.95em;
            line-height: 1.5;
            text-align: left;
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

        .error-message {
            background: #f8d7da;
            color: #721c24;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            border-left: 5px solid #dc3545;
            display: none;
        }

        .medical-disclaimer {
            background: #fff3cd;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            border-left: 5px solid #ffc107;
        }

        .feature-importance {
            margin-top: 30px;
            padding: 20px;
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }

        .feature-title {
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
        }

        .legend {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 20px;
            margin-top: 15px;
            font-size: 0.9em;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .color-box {
            width: 20px;
            height: 20px;
            border-radius: 3px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .gradcam-container {
                grid-template-columns: 1fr;
            }
            
            .model-results {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 AI Wrist Fracture Detection with Explainability</h1>
            <p>Advanced machine learning with visual explanations of AI decision-making</p>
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
                <div id="errorMessage" class="error-message"></div>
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

                <div class="explanation-section">
                    <div class="explanation-title">🔍 AI Decision Explanation (GradCAM)</div>
                    <p style="text-align: center; color: #666; margin-bottom: 30px;">
                        The heatmaps below show which areas of the X-ray image each AI model focused on when making its prediction.
                        Red/yellow areas indicate high importance, while blue areas indicate low importance.
                    </p>
                    
                    <div class="gradcam-container">
                        <div class="gradcam-card" id="densenetGradcamCard">
                            <div class="gradcam-title">🧠 DenseNet Focus Areas</div>
                            <img id="densenetGradcam" class="gradcam-image" alt="DenseNet GradCAM" style="display: none;">
                            <div class="gradcam-description" id="densenetDescription">
                                This model uses deep convolutional layers to analyze bone structure and identify potential fracture patterns.
                            </div>
                        </div>
                        
                        <div class="gradcam-card" id="lstmGradcamCard">
                            <div class="gradcam-title">🔄 LSTM Model Focus Areas</div>
                            <img id="lstmGradcam" class="gradcam-image" alt="LSTM GradCAM" style="display: none;">
                            <div class="gradcam-description" id="lstmDescription">
                                This model analyzes sequential patterns and spatial relationships to detect fractures.
                            </div>
                        </div>
                    </div>

                    <div class="legend">
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #000080, #0000ff);"></div>
                            <span>Low Importance</span>
                        </div>
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #008000, #ffff00);"></div>
                            <span>Medium Importance</span>
                        </div>
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #ff8000, #ff0000);"></div>
                            <span>High Importance</span>
                        </div>
                    </div>
                    
                    <div class="medical-disclaimer">
                        <h4>⚕️ Medical Disclaimer</h4>
                        <p>This AI system is for educational and research purposes only. The visualizations show areas the AI models focus on but should not be used as the sole basis for medical diagnosis. Always consult qualified medical professionals for proper diagnosis and treatment.</p>
                    </div>
                </div>

                <div style="text-align: center; margin-top: 30px;">
                    <button class="reset-button" onclick="resetAnalysis()">Analyze Another Image</button>
                </div>
            </div>
        </div>
    </div>

    <div class="processing-overlay" id="processingOverlay">
        <div class="processing-content">
            <div class="spinner"></div>
            <h3>Analyzing X-ray Image...</h3>
            <p>AI models are processing your image and generating explanations</p>
        </div>
    </div>

    <script>
        const uploadZone = document.getElementById('uploadZone');
        const fileInput = document.getElementById('fileInput');
        const imagePreview = document.getElementById('imagePreview');
        const uploadSection = document.getElementById('uploadSection');
        const resultsSection = document.getElementById('resultsSection');
        const processingOverlay = document.getElementById('processingOverlay');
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

            if (file.size > 10 * 1024 * 1024) {
                showError('File size too large. Please select an image under 10MB.');
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                errorMessage.style.display = 'none';
                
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
            uploadSection.style.display = 'none';
            processingOverlay.style.display = 'flex';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/predict_with_gradcam', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                processingOverlay.style.display = 'none';
                if (data.success) {
                    showResults(data);
                } else {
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

            // Update prediction card color
            const predictionCard = document.querySelector('.prediction-card');
            if (ensembleScore > 0.5) {
                predictionCard.style.background = 'linear-gradient(135deg, #dc3545 0%, #c82333 100%)';
            } else {
                predictionCard.style.background = 'linear-gradient(135deg, #28a745 0%, #20c997 100%)';
            }

            // Show GradCAM images if available
            if (data.densenet_gradcam) {
                const densenetImg = document.getElementById('densenetGradcam');
                densenetImg.src = data.densenet_gradcam;
                densenetImg.style.display = 'block';
            }

            if (data.lstm_gradcam) {
                const lstmImg = document.getElementById('lstmGradcam');
                lstmImg.src = data.lstm_gradcam;
                lstmImg.style.display = 'block';
            }

            resultsSection.style.display = 'block';
        }

        function resetToUpload() {
            uploadSection.style.display = 'block';
            resultsSection.style.display = 'none';
        }

        function resetAnalysis() {
            uploadSection.style.display = 'block';
            resultsSection.style.display = 'none';
            imagePreview.style.display = 'none';
            imagePreview.src = '';
            fileInput.value = '';
            errorMessage.style.display = 'none';
            
            // Hide GradCAM images
            document.getElementById('densenetGradcam').style.display = 'none';
            document.getElementById('lstmGradcam').style.display = 'none';
        }
    </script>
</body>
</html>
"""

@flask_app.route('/')
def index():
    return render_template_string(ENHANCED_HTML)

import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string, jsonify
from PIL import Image
import cv2
import logging
import base64
import io
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tensorflow.keras.models import Model

logging.basicConfig(level=logging.INFO)

# ---- Load Saved Models ----
densenet_model = tf.keras.models.load_model('densenet_best.h5', compile=False)
lstm_model = tf.keras.models.load_model('lstm_best.h5', compile=False)

# ---- GradCAM Implementation ----
class GradCAM:
    def __init__(self, model, layer_name=None):
        self.model = model
        self.layer_name = layer_name
        
        # If no layer specified, find the last convolutional layer
        if layer_name is None:
            for layer in reversed(model.layers):
                if len(layer.output_shape) == 4:  # 4D tensor (batch, height, width, channels)
                    self.layer_name = layer.name
                    break
        
        # Create a model that maps the input image to the activations of the target layer
        # and the output predictions
        self.grad_model = Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(self.layer_name).output, model.output]
        )
    
    def generate_heatmap(self, image, class_idx=None):
        """
        Generate GradCAM heatmap for the given image
        
        Args:
            image: Input image (batch_size, height, width, channels)
            class_idx: Target class index (if None, uses predicted class)
        
        Returns:
            heatmap: GradCAM heatmap
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Record operations for automatic differentiation
        with tf.GradientTape() as tape:
            # Get the activations of the target layer and the model predictions
            conv_outputs, predictions = self.grad_model(image)
            
            # If class_idx is None, use the top predicted class
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            # Extract the prediction for the target class
            class_output = predictions[:, class_idx]
        
        # Compute gradients of the class output with respect to the feature map
        grads = tape.gradient(class_output, conv_outputs)
        
        # Global average pooling of the gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the feature maps by the gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize the heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.6, colormap=cv2.COLORMAP_JET):
        """
        Overlay the heatmap on the original image
        
        Args:
            heatmap: GradCAM heatmap
            original_image: Original input image
            alpha: Transparency for overlay
            colormap: OpenCV colormap
        
        Returns:
            overlayed_image: Image with heatmap overlay
        """
        # Resize heatmap to match original image
        if len(original_image.shape) == 4:
            original_image = original_image[0]
        
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Ensure original image is in the right format
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay heatmap on original image
        overlayed = cv2.addWeighted(original_image, 1-alpha, heatmap_colored, alpha, 0)
        
        return overlayed

def find_best_conv_layer(model, model_name="model"):
    """Find the best convolutional layer for GradCAM visualization"""
    conv_layers = []
    for i, layer in enumerate(model.layers):
        if len(layer.output_shape) == 4 and 'conv' in layer.name.lower():
            conv_layers.append((layer.name, i))
    
    if conv_layers:
        # Return the last convolutional layer
        best_layer = conv_layers[-1][0]
        logging.info(f"Using layer '{best_layer}' for {model_name} GradCAM")
        return best_layer
    else:
        # Fallback to last layer with 4D output
        for layer in reversed(model.layers):
            if len(layer.output_shape) == 4:
                logging.info(f"Using layer '{layer.name}' for {model_name} GradCAM")
                return layer.name
        
        logging.warning(f"No suitable layer found for {model_name} GradCAM")
        return None

def image_to_base64(image):
    """Convert image array to base64 string for web display"""
    # Ensure image is uint8
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    # Convert to PIL Image
    pil_image = Image.fromarray(image)
    
    # Save to bytes
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    
    # Encode to base64
    base64_str = base64.b64encode(buffer.getvalue()).decode()
    
    return f"data:image/png;base64,{base64_str}"

# ---- Initialize GradCAM for both models ----
densenet_gradcam = None
lstm_gradcam = None

try:
    densenet_layer = find_best_conv_layer(densenet_model, "DenseNet")
    if densenet_layer:
        densenet_gradcam = GradCAM(densenet_model, densenet_layer)
        logging.info("DenseNet GradCAM initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize DenseNet GradCAM: {e}")

try:
    lstm_layer = find_best_conv_layer(lstm_model, "LSTM")
    if lstm_layer:
        lstm_gradcam = GradCAM(lstm_model, lstm_layer)
        logging.info("LSTM GradCAM initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize LSTM GradCAM: {e}")

# ---- Preprocessing Function ----
def preprocess_image(image, size=224):
    """Preprocess image for model input"""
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

# Enhanced HTML Interface with GradCAM visualization
ENHANCED_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Wrist Fracture Detection with Explainability</title>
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
            max-width: 1400px;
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

        .explanation-section {
            margin-top: 40px;
            padding: 30px;
            background: #f8f9fa;
            border-radius: 15px;
        }

        .explanation-title {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 20px;
            text-align: center;
            color: #333;
        }

        .gradcam-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 30px;
            margin-bottom: 30px;
        }

        .gradcam-card {
            background: white;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            text-align: center;
        }

        .gradcam-title {
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
        }

        .gradcam-image {
            max-width: 100%;
            border-radius: 10px;
            margin-bottom: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }

        .gradcam-description {
            color: #666;
            font-size: 0.95em;
            line-height: 1.5;
            text-align: left;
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

        .error-message {
            background: #f8d7da;
            color: #721c24;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            border-left: 5px solid #dc3545;
            display: none;
        }

        .medical-disclaimer {
            background: #fff3cd;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            border-left: 5px solid #ffc107;
        }

        .feature-importance {
            margin-top: 30px;
            padding: 20px;
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }

        .feature-title {
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
        }

        .legend {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 20px;
            margin-top: 15px;
            font-size: 0.9em;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .color-box {
            width: 20px;
            height: 20px;
            border-radius: 3px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .gradcam-container {
                grid-template-columns: 1fr;
            }
            
            .model-results {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 AI Wrist Fracture Detection with Explainability</h1>
            <p>Advanced machine learning with visual explanations of AI decision-making</p>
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
                <div id="errorMessage" class="error-message"></div>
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

                <div class="explanation-section">
                    <div class="explanation-title">🔍 AI Decision Explanation (GradCAM)</div>
                    <p style="text-align: center; color: #666; margin-bottom: 30px;">
                        The heatmaps below show which areas of the X-ray image each AI model focused on when making its prediction.
                        Red/yellow areas indicate high importance, while blue areas indicate low importance.
                    </p>
                    
                    <div class="gradcam-container">
                        <div class="gradcam-card" id="densenetGradcamCard">
                            <div class="gradcam-title">🧠 DenseNet Focus Areas</div>
                            <img id="densenetGradcam" class="gradcam-image" alt="DenseNet GradCAM" style="display: none;">
                            <div class="gradcam-description" id="densenetDescription">
                                This model uses deep convolutional layers to analyze bone structure and identify potential fracture patterns.
                            </div>
                        </div>
                        
                        <div class="gradcam-card" id="lstmGradcamCard">
                            <div class="gradcam-title">🔄 LSTM Model Focus Areas</div>
                            <img id="lstmGradcam" class="gradcam-image" alt="LSTM GradCAM" style="display: none;">
                            <div class="gradcam-description" id="lstmDescription">
                                This model analyzes sequential patterns and spatial relationships to detect fractures.
                            </div>
                        </div>
                    </div>

                    <div class="legend">
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #000080, #0000ff);"></div>
                            <span>Low Importance</span>
                        </div>
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #008000, #ffff00);"></div>
                            <span>Medium Importance</span>
                        </div>
                        <div class="legend-item">
                            <div class="color-box" style="background: linear-gradient(to right, #ff8000, #ff0000);"></div>
                            <span>High Importance</span>
                        </div>
                    </div>
                    
                    <div class="medical-disclaimer">
                        <h4>⚕️ Medical Disclaimer</h4>
                        <p>This AI system is for educational and research purposes only. The visualizations show areas the AI models focus on but should not be used as the sole basis for medical diagnosis. Always consult qualified medical professionals for proper diagnosis and treatment.</p>
                    </div>
                </div>

                <div style="text-align: center; margin-top: 30px;">
                    <button class="reset-button" onclick="resetAnalysis()">Analyze Another Image</button>
                </div>
            </div>
        </div>
    </div>

    <div class="processing-overlay" id="processingOverlay">
        <div class="processing-content">
            <div class="spinner"></div>
            <h3>Analyzing X-ray Image...</h3>
            <p>AI models are processing your image and generating explanations</p>
        </div>
    </div>

    <script>
        const uploadZone = document.getElementById('uploadZone');
        const fileInput = document.getElementById('fileInput');
        const imagePreview = document.getElementById('imagePreview');
        const uploadSection = document.getElementById('uploadSection');
        const resultsSection = document.getElementById('resultsSection');
        const processingOverlay = document.getElementById('processingOverlay');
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

            if (file.size > 10 * 1024 * 1024) {
                showError('File size too large. Please select an image under 10MB.');
                return;
            }

            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
                errorMessage.style.display = 'none';
                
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
            uploadSection.style.display = 'none';
            processingOverlay.style.display = 'flex';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/predict_with_gradcam', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                processingOverlay.style.display = 'none';
                if (data.success) {
                    showResults(data);
                } else {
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

            // Update prediction card color
            const predictionCard = document.querySelector('.prediction-card');
            if (ensembleScore > 0.5) {
                predictionCard.style.background = 'linear-gradient(135deg, #dc3545 0%, #c82333 100%)';
            } else {
                predictionCard.style.background = 'linear-gradient(135deg, #28a745 0%, #20c997 100%)';
            }

            // Show GradCAM images if available
            if (data.densenet_gradcam) {
                const densenetImg = document.getElementById('densenetGradcam');
                densenetImg.src = data.densenet_gradcam;
                densenetImg.style.display = 'block';
            }

            if (data.lstm_gradcam) {
                const lstmImg = document.getElementById('lstmGradcam');
                lstmImg.src = data.lstm_gradcam;
                lstmImg.style.display = 'block';
            }

            resultsSection.style.display = 'block';
        }

        function resetToUpload() {
            uploadSection.style.display = 'block';
            resultsSection.style.display = 'none';
        }

        function resetAnalysis() {
            uploadSection.style.display = 'block';
            resultsSection.style.display = 'none';
            imagePreview.style.display = 'none';
            imagePreview.src = '';
            fileInput.value = '';
            errorMessage.style.display = 'none';
            
            // Hide GradCAM images
            document.getElementById('densenetGradcam').style.display = 'none';
            document.getElementById('lstmGradcam').style.display = 'none';
        }
    </script>
</body>
</html>
"""

@flask_app.route('/')
def index():
    return render_template_string(ENHANCED_HTML)

@flask_app.route('/predict_with_gradcam', methods=['POST'])
def predict_with_gradcam():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            return jsonify({'success': False, 'error': 'Unsupported file format'})
        
        # Process the image
        image_pil = Image.open(file)
        image = preprocess_image(image_pil)
        
        # Make predictions
        densenet_pred = densenet_model.predict(np.expand_dims(image, axis=0))[0][0]
        lstm_pred = lstm_model.predict(np.expand_dims(image, axis=0))[0][0]
        
        # Ensemble prediction (simple average)
        ensemble_score = (densenet_pred + lstm_pred) / 2
        prediction = "Fracture" if ensemble_score > 0.5 else "No Fracture"
        
        # Generate GradCAM heatmaps
        densenet_gradcam_img = None
        lstm_gradcam_img = None
        
        if densenet_gradcam:
            try:
                heatmap = densenet_gradcam.generate_heatmap(image)
                densenet_gradcam_img = densenet_gradcam.overlay_heatmap(heatmap, image)
                densenet_gradcam_img = image_to_base64(densenet_gradcam_img)
            except Exception as e:
                logging.error(f"Error generating DenseNet GradCAM: {e}")
        
        if lstm_gradcam:
            try:
                heatmap = lstm_gradcam.generate_heatmap(image)
                lstm_gradcam_img = lstm_gradcam.overlay_heatmap(heatmap, image)
                lstm_gradcam_img = image_to_base64(lstm_gradcam_img)
            except Exception as e:
                logging.error(f"Error generating LSTM GradCAM: {e}")
        
        # Prepare response
        response = {
            'success': True,
            'prediction': prediction,
            'ensemble_score': float(ensemble_score),
            'densenet_score': float(densenet_pred),
            'lstm_score': float(lstm_pred),
            'densenet_gradcam': densenet_gradcam_img,
            'lstm_gradcam': lstm_gradcam_img
        }
        
        return jsonify(response)
    
    except Exception as e:
        logging.error(f"Error in predict_with_gradcam: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    flask_app.run(debug=True, host='0.0.0.0', port=5000)