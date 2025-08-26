import os
import random
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Reshape, LSTM, BatchNormalization, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import AUC, BinaryAccuracy
from tensorflow_addons.metrics import CohenKappa
from sklearn.utils import compute_class_weight
import albumentations as A
from joblib import dump
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from flask import Flask, request, render_template_string
import uvicorn
import time
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Set random seeds for reproducibility
seed = 3352024
os.environ['PYTHONHASHSEED'] = str(seed)
random.seed(seed)
tf.random.set_seed(seed)
np.random.seed(seed)

# Dataset Access
def load_mura_wrist_dataframe(folder, subset='train'):
    dataset = []
    wrist_path = os.path.join(folder, 'XR_WRIST')
    if not os.path.exists(wrist_path):
        raise FileNotFoundError(f"Wrist path not found: {wrist_path}")
    for patient_id in os.listdir(wrist_path):
        patient_path = os.path.join(wrist_path, patient_id)
        if not os.path.isdir(patient_path):
            continue
        for study_folder in os.listdir(patient_path):
            label = 1 if 'positive' in study_folder.lower() else 0
            study_path = os.path.join(patient_path, study_folder)
            if not os.path.isdir(study_path):
                continue
            for img_name in os.listdir(study_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(study_path, img_name)
                    try:
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            logging.warning(f"Failed to load image: {img_path}")
                            continue
                        dataset.append({'img_path': img_path, 'label': label, 'patient_id': patient_id})
                    except Exception as e:
                        logging.warning(f"Error loading image {img_path}: {e}")
                        continue
    df = pd.DataFrame(dataset)
    logging.info(f"[{subset}] Loaded {len(df)} MURA wrist images")
    return df

def split_dataset(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    patients = df['patient_id'].unique()
    np.random.shuffle(patients)
    train_size = int(train_ratio * len(patients))
    val_size = int(val_ratio * len(patients))
    train_patients = patients[:train_size]
    val_patients = patients[train_size:train_size + val_size]
    test_patients = patients[train_size + val_size:]
    train_df = df[df['patient_id'].isin(train_patients)]
    val_df = df[df['patient_id'].isin(val_patients)]
    test_df = df[df['patient_id'].isin(test_patients)]
    logging.info(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
    return train_df, val_df, test_df

def balance_dataset(df):
    neg = df[df['label'] == 0]
    pos = df[df['label'] == 1]
    neg_count, pos_count = len(neg), len(pos)
    logging.info(f"Original dataset - Negative: {neg_count}, Positive: {pos_count}")
    if neg_count > pos_count:
        neg = neg.sample(pos_count, random_state=seed)
    elif pos_count > neg_count:
        pos = pos.sample(neg_count, random_state=seed)
    balanced_df = pd.concat([neg, pos]).sample(frac=1, random_state=seed).reset_index(drop=True)
    logging.info(f"Balanced dataset - Total: {len(balanced_df)}")
    return balanced_df

# Preprocessing and Augmentation
def preprocess_image(image_input, size=224):
    try:
        if isinstance(image_input, str):
            image = cv2.imread(image_input, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to load image: {image_input}")
        else:
            if isinstance(image_input, Image.Image):
                image = np.array(image_input)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image = clahe.apply(image)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        image = cv2.resize(image, (size, size))
        image = image / 255.0
        if image.shape != (size, size, 3):
            raise ValueError(f"Inconsistent image shape: {image.shape}")
        return image
    except Exception as e:
        logging.error(f"Preprocessing error: {e}")
        raise

augmentations = A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.Rotate(limit=30, p=0.5),
    A.HorizontalFlip(p=0.5),
])

def augment_image(image):
    augmented = augmentations(image=image)['image']
    # Ensure final size is 224x224x3
    augmented = cv2.resize(augmented, (224, 224))
    if augmented.shape != (224, 224, 3):
        logging.warning(f"Augmentation produced inconsistent shape: {augmented.shape}")
        augmented = cv2.cvtColor(augmented, cv2.COLOR_GRAY2RGB) if augmented.shape[2] != 3 else augmented
    return augmented

class CustomDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, dataframe, batch_size=16, target_size=(224, 224), shuffle=True):
        self.dataframe = dataframe
        self.batch_size = batch_size
        self.target_size = target_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.dataframe))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.dataframe) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_x = []
        batch_y = []
        for i in batch_indices:
            row = self.dataframe.iloc[i]
            try:
                img = preprocess_image(row['img_path'])
                if self.shuffle:
                    img = augment_image(img)
                if img.shape != (224, 224, 3):
                    logging.warning(f"Image {row['img_path']} has shape {img.shape}")
                    continue
                batch_x.append(img)
                batch_y.append(row['label'])
                logging.debug(f"Processed image: {row['img_path']}, shape: {img.shape}")
            except Exception as e:
                logging.warning(f"Error processing image {row['img_path']}: {e}")
                continue
        if not batch_x:
            logging.error("Empty batch generated")
            return np.zeros((0, self.target_size[0], self.target_size[1], 3)), np.zeros(0)
        batch_x = np.array(batch_x, dtype=np.float32)
        batch_y = np.array(batch_y, dtype=np.float32)
        if batch_x.shape[0] == 0:
            logging.error("No valid images in batch")
            return np.zeros((0, self.target_size[0], self.target_size[1], 3)), np.zeros(0)
        return batch_x, batch_y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

# Model Architectures
def build_densenet169():
    base_model = DenseNet169(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid', name='output')(x)
    return Model(inputs=base_model.input, outputs=output)

def build_densenet_lstm():
    base_model = DenseNet169(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(256, activation='relu')(x)
    x = Reshape((1, 256))(x)
    x = LSTM(128, return_sequences=True)(x)
    x = LSTM(64)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)
    return Model(inputs=base_model.input, outputs=output)

def compile_model(model, lr=1e-3):
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=[AUC(name='auc'), BinaryAccuracy(name='accuracy'), CohenKappa(name='kappa', num_classes=2)]
    )
    return model

# Model Evaluation
def evaluate_models(models, test_gen):
    results = []
    for model, name in models:
        start = time.time()
        loss, auc, acc, kappa = model.evaluate(test_gen)
        latency = (time.time() - start) / len(test_gen)
        results.append({
            'Model': name,
            'Loss': loss,
            'AUC': auc,
            'Accuracy': acc,
            'Kappa': kappa,
            'Latency (s/batch)': latency
        })
        logging.info(f"{name} - Loss: {loss:.4f}, AUC: {auc:.4f}, Accuracy: {acc:.4f}, Kappa: {kappa:.4f}, Latency: {latency:.4f} s/batch")
    return pd.DataFrame(results)

# FastAPI for Inference
app = FastAPI()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def verify_token(token: str):
    if token != "dummy_token":  # Replace with secure JWT/OAuth2
        raise HTTPException(status_code=401, detail="Invalid token")
    return token

@app.post("/predict")
async def predict(file: UploadFile = File(...), token: str = Depends(oauth2_scheme)):
    verify_token(token)
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Unsupported file format")
    try:
        image = Image.open(file.file)
        image_np = preprocess_image(image)
        densenet_pred = densenet_model.predict(image_np[None, ...], verbose=0)[0]
        lstm_pred = lstm_model.predict(image_np[None, ...], verbose=0)[0]
        pred = 0.5 * densenet_pred + 0.5 * lstm_pred
        return {
            "prediction": "Fracture" if pred > 0.5 else "No Fracture",
            "confidence": float(pred)
        }
    except Exception as e:
        logging.error(f"API prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {e}")

# Flask Web Application
flask_app = Flask(__name__)

UPLOAD_HTML = """
<!DOCTYPE html>
<html>
<head><title>Wrist Fracture Detection</title></head>
<body>
    <h1>Wrist Fracture Detection</h1>
    <form method="post" enctype="multipart/form-data">
        <input type="file" name="file" accept=".png,.jpg,.jpeg">
        <input type="submit" value="Upload">
    </form>
</body>
</html>
"""

RESULT_HTML = """
<!DOCTYPE html>
<html>
<head><title>Prediction Result</title></head>
<body>
    <h1>Prediction Result</h1>
    <p>Prediction: {{ prediction }}</p>
    <p>Confidence: {{ confidence }}</p>
    <a href="/">Upload another image</a>
</body>
</html>
"""

@flask_app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded", 400
        file = request.files['file']
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            return "Unsupported file format", 400
        try:
            image = Image.open(file)
            image_np = preprocess_image(image)
            densenet_pred = densenet_model.predict(image_np[None, ...], verbose=0)[0]
            lstm_pred = lstm_model.predict(image_np[None, ...], verbose=0)[0]
            pred = 0.5 * densenet_pred + 0.5 * lstm_pred
            return render_template_string(RESULT_HTML, prediction='Fracture' if pred > 0.5 else 'No Fracture', confidence=f"{pred:.2f}")
        except Exception as e:
            logging.error(f"Flask prediction error: {e}")
            return f"Error processing image: {e}", 500
    return render_template_string(UPLOAD_HTML)

# Main Pipeline
if __name__ == '__main__':
    # Load and split dataset
    df = load_mura_wrist_dataframe(r'D:\final_fypcode\train', 'train')
    

    if df.empty:
        logging.error("No valid images loaded. Exiting.")
        exit(1)
    train_df, valid_df, test_df = split_dataset(df)
    train_df = balance_dataset(train_df)

    # Compute class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label']), y=train_df['label'])
    class_weight_dict = dict(enumerate(class_weights))

    # Create data generators
    train_gen = CustomDataGenerator(train_df, batch_size=16, target_size=(224, 224))
    valid_gen = CustomDataGenerator(valid_df, batch_size=16, target_size=(224, 224), shuffle=False)
    test_gen = CustomDataGenerator(test_df, batch_size=16, target_size=(224, 224), shuffle=False)

    # Build and train DenseNet169
    densenet_model = compile_model(build_densenet169(), lr=1e-3)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3),
        tf.keras.callbacks.ModelCheckpoint('densenet_best.h5', monitor='val_auc', save_best_only=True, mode='max')
    ]
    densenet_model.fit(train_gen, validation_data=valid_gen, epochs=20, class_weight=class_weight_dict, callbacks=callbacks, verbose=1)
    densenet_model.trainable = True
    densenet_model = compile_model(densenet_model, lr=1e-5)
    densenet_model.fit(train_gen, validation_data=valid_gen, epochs=40, class_weight=class_weight_dict, callbacks=callbacks, verbose=1)
    dump(densenet_model, 'densenet_wrist.joblib')

    # Build and train LSTM
    lstm_model = compile_model(build_densenet_lstm(), lr=1e-3)
    callbacks_lstm = [
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
        tf.keras.callbacks.ReduceLROanPlateau(monitor='val_loss', factor=0.2, patience=3),
        tf.keras.callbacks.ModelCheckpoint('lstm_best.h5', monitor='val_auc', save_best_only=True, mode='max')
    ]
    lstm_model.fit(train_gen, validation_data=valid_gen, epochs=20, class_weight=class_weight_dict, callbacks=callbacks_lstm, verbose=1)
    lstm_model.trainable = True
    lstm_model = compile_model(lstm_model, lr=1e-5)
    lstm_model.fit(train_gen, validation_data=valid_gen, epochs=40, class_weight=class_weight_dict, callbacks=callbacks_lstm, verbose=1)
    dump(lstm_model, 'densenet_lstm_wrist.joblib')

    # Evaluate models
    models = [(densenet_model, 'DenseNet169'), (lstm_model, 'LSTM')]
    results = evaluate_models(models, test_gen)
    print(results)
    logging.info("Model Comparison:\n%s", results)

    # Run Flask app
    logging.info("Starting Flask app at http://localhost:5000")
    flask_app.run(host='0.0.0.0', port=5000)

    # To run FastAPI: `uvicorn wrist_fracture_pipeline:app --host 0.0.0.0 --port 8000`