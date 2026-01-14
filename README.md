# 🧠 Brain Tumor Detection with Explainable AI (Grad-CAM)

This project presents an end-to-end deep learning pipeline for brain tumor classification from MRI images using transfer learning and explainable AI techniques.

## 🔍 Problem Statement
Brain tumor diagnosis from MRI scans is a challenging medical imaging problem. This project explores automated classification while providing visual explanations to improve trust and interpretability.

## 🧠 Model Architecture
- Base Model: ResNet50 (ImageNet pre-trained)
- Fine-tuning with class-weighted loss
- Multi-class classification:
  - Glioma
  - Meningioma
  - Pituitary Tumor
  - No Tumor

## 🧪 Techniques Used
- Transfer Learning
- Data Augmentation
- Class Imbalance Handling
- Grad-CAM for Explainability
- Streamlit-based UI for inference

## ⚠️ Disclaimer
This is a research prototype intended for educational and experimental purposes only. It is not a clinical diagnostic tool.

## 🚀 Future Work
- Improved dataset balancing
- Advanced explainability methods
- Clinical validation
- Ensemble models

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- Streamlit

