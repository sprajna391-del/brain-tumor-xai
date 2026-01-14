import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import tensorflow as tf
from tensorflow.keras import backend as K

# ----------------------------
# Step 1: Load the saved model
# ----------------------------
model_path = "brain_tumor_model.h5"
model = load_model(model_path)
print("Model loaded successfully!")

# ----------------------------
# Step 2: Pick a random test image
# ----------------------------
testing_dir = "data/brain_tumor_dataset/Testing"
subfolders = [f.path for f in os.scandir(testing_dir) if f.is_dir()]

if not subfolders:
    raise ValueError("No subfolders found in Testing directory!")

chosen_folder = random.choice(subfolders)
image_files = [f for f in os.listdir(chosen_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

if not image_files:
    raise ValueError(f"No images found in folder {chosen_folder}!")

test_img_path = os.path.join(chosen_folder, random.choice(image_files))
print("Using image:", test_img_path)

# ----------------------------
# Step 3: Preprocess the image
# ----------------------------
img_height, img_width = 224, 224

def load_and_preprocess(img_path, target_size=(img_height, img_width)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Make batch of 1
    img_array /= 255.0  # Normalize
    return img_array, img

img_array, raw_img = load_and_preprocess(test_img_path)

# ----------------------------
# Step 4: Make a prediction
# ----------------------------
preds = model.predict(img_array)
class_idx = np.argmax(preds[0])
class_labels = list(train_gen.class_indices.keys()) if 'train_gen' in globals() else ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']
pred_class = class_labels[class_idx]
confidence = preds[0][class_idx]

print(f"Predicted class: {pred_class} ({confidence*100:.2f}%)")

# ----------------------------
# Step 5: Grad-CAM Explanation
# ----------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Find last convolutional layer automatically
for layer in reversed(model.layers):
    if 'conv' in layer.name:
        last_conv_layer_name = layer.name
        break

heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)

# ----------------------------
# Step 6: Overlay heatmap on original image
# ----------------------------
import cv2

img = cv2.cvtColor(np.array(raw_img), cv2.COLOR_RGB2BGR)
heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
heatmap = np.uint8(255 * heatmap)
heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
superimposed_img = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)

# Save and show
output_path = "gradcam_result.jpg"
cv2.imwrite(output_path, superimposed_img)
print(f"Grad-CAM result saved as {output_path}")

plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
