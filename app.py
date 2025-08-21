from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.inception_resnet_v2 import InceptionResNetV2, preprocess_input

app = Flask(__name__)

# Constants
IMAGE_SIZE = 256

# Load the trained model
model = load_model('Art_Colorization_Model.h5', compile=False)

# Load InceptionResNetV2 for embeddings
inception = InceptionResNetV2(weights='imagenet', include_top=True)

def create_inception_embedding(grayscale_rgb_image):
    resized_img = cv2.resize(grayscale_rgb_image, (299, 299))  # Resize for Inception
    img_rgb = np.expand_dims(resized_img, axis=0)
    img_rgb = preprocess_input(img_rgb)
    embed = inception.predict(img_rgb)
    return embed

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/colorize', methods=['POST'])
def colorize():
    if 'image' not in request.files:
        return 'No image uploaded', 400

    file = request.files['image']
    if file.filename == '':
        return 'No selected file', 400

    # Save uploaded file
    filepath = os.path.join('static', 'outputs', file.filename)
    file.save(filepath)

    # Load grayscale image and prepare
    gray_img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    gray_img = cv2.resize(gray_img, (IMAGE_SIZE, IMAGE_SIZE))
    gray_rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)

    # Normalize and reshape input
    gray_norm = gray_img.astype('float32') / 255.0
    gray_input = gray_norm.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)

    # Get Inception embedding
    embed = create_inception_embedding(gray_rgb)

    # Predict ab channels
    pred_ab = model.predict([gray_input, embed])[0]
    pred_ab = pred_ab * 128  # Denormalize to original LAB scale

    # Prepare full LAB image
    lab_output = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3))
    lab_output[:, :, 0] = gray_norm * 100  # L channel (0–100)
    lab_output[:, :, 1:] = pred_ab         # ab channels (-128 to 127)

    # Convert LAB to RGB and clip values
    lab_output = lab_output.astype(np.float32)
    rgb_output = cv2.cvtColor(lab_output, cv2.COLOR_LAB2RGB)
    rgb_output = np.clip(rgb_output * 255, 0, 255).astype(np.uint8)

    # Save output
    output_path = os.path.join('static', 'uploads', 'black_and_white' + file.filename)
    cv2.imwrite(output_path, cv2.cvtColor(rgb_output, cv2.COLOR_RGB2BGR))

    return render_template('result.html', original=filepath, colorized=output_path)

if __name__ == '__main__':
    os.makedirs('static/outputs', exist_ok=True)
    os.makedirs('static/uploads', exist_ok=True)
    app.run(debug=True)
