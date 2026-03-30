import os
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from function import make_gradcam_heatmap, save_and_get_cam_image
import numpy as np


from function import make_gradcam_heatmap, save_and_get_cam_image  # Import helper functions

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

model = load_model('./model.h5')
labels = ['NORMAL', 'PNEUMONIA']

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Validate and save upload
        if 'file' not in request.files or request.files['file'].filename == '':
            return redirect(request.url)
        file = request.files['file']
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Preprocess
        img = image.load_img(filepath, target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0
        img_array_exp = np.expand_dims(img_array, axis=0)

        # Prediction
        preds = model.predict(img_array_exp)[0]
        pred_idx = np.argmax(preds)
        label = labels[pred_idx]
        confidence = preds[pred_idx] * 100

        # Grad-CAM (separate)
        heatmap = make_gradcam_heatmap(img_array_exp, model, 'block5_conv4', pred_idx)
        cam_filename = save_and_get_cam_image(filepath, heatmap)

        return render_template('index.html', filename=file.filename,
                               cam_filename=cam_filename,
                               label=label, confidence=confidence)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
