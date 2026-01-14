import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
import os
import cv2

# Paths
model_path = "brain_tumor_model.h5"
test_dir = "data/brain_tumor_dataset/Testing"
output_dir = "gradcam_results"

# Create output folder
os.makedirs(output_dir, exist_ok=True)

# Load model
model = load_model(model_path)
print("Model loaded successfully!")

# Get class names from folder names
class_names = sorted(os.listdir(test_dir))
print("Classes:", class_names)

# Preprocess image
def load_and_preprocess(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    img_array /= 255.0  # normalize
    return img_array, img

# Grad-CAM function
def generate_gradcam(img_array, raw_img, model, class_idx, last_conv_layer_name="conv5_block3_out"):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    # Overlay heatmap
    heatmap = cv2.resize(heatmap, (raw_img.size[0], raw_img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    raw_img_cv = cv2.cvtColor(np.array(raw_img), cv2.COLOR_RGB2BGR)
    superimposed_img = cv2.addWeighted(raw_img_cv, 0.6, heatmap, 0.4, 0)
    return superimposed_img

# Loop through all test images
for cls in class_names:
    cls_path = os.path.join(test_dir, cls)
    cls_output_dir = os.path.join(output_dir, cls)
    os.makedirs(cls_output_dir, exist_ok=True)

    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)
        try:
            img_array, raw_img = load_and_preprocess(img_path)
            preds = model.predict(img_array)
            pred_class_idx = np.argmax(preds)

            # Generate Grad-CAM
            gradcam_img = generate_gradcam(img_array, raw_img, model, pred_class_idx)

            # Save image
            output_path = os.path.join(cls_output_dir, f"gradcam_{img_name}")
            cv2.imwrite(output_path, gradcam_img)
        except Exception as e:
            print(f"Skipped {img_path} due to error: {e}")

print(f"\nAll Grad-CAM results saved in '{output_dir}' folder.")
