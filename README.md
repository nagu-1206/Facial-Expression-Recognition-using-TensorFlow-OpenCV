# 🎭 Real-Time Facial Emotion Recognition System using CNN

## 📌 Overview

This project is a Real-Time Facial Emotion Recognition System built using Convolutional Neural Networks (CNN), TensorFlow, and OpenCV.

The system detects human faces through a webcam and classifies emotions into:

- Angry 😠
- Happy 😄
- Neutral 😐
- Sad 😢
- Surprise 😲

The model was trained on the FER-2013 dataset containing 24,000+ grayscale facial images.

---

## 🚀 Features

- Real-time face detection using OpenCV
- Emotion classification using Deep Learning (CNN)
- Stable prediction smoothing to reduce flickering
- Data augmentation for improved accuracy
- 70%+ validation accuracy
- Press 'q' or ESC to exit webcam safely

---

## 🧠 Technologies Used

- Python 3.10
- TensorFlow / Keras
- OpenCV
- NumPy
- SciPy
- CNN (Convolutional Neural Networks)

---

## 📂 Project Structure

Emotion-Detection/
│
├── prepare_dataset.py        # Converts FER CSV into image folders
├── train_model.py            # CNN training script
├── emotion_detection.py      # Real-time webcam detection
├── README.md
└── .gitignore

(Note: dataset, virtual environment, and model file are excluded from GitHub)

---

## 📊 Model Architecture

- 3 Convolutional Layers
- Batch Normalization
- Max Pooling Layers
- Dense Layer (256 neurons)
- Dropout (0.5)
- Softmax Output Layer

---

## 📈 Dataset

FER-2013 Dataset  
- 48x48 grayscale facial images  
- Originally 7 emotions  
- Trained on 5 emotions for better stability  

---

## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
 gitclone https://github.com/nagu-1206/Facial-Expression-Recognition-using-TensorFlow-OpenCV

Create Virtual Environment
python -m venv emotion_env
emotion_env\Scripts\activate

Install Dependencies
pip install tensorflow==2.13.0
pip install opencv-python==4.8.1.78
pip install numpy==1.24.3
pip install scipy==1.10.1
pip install pandas

🏋️ Train the Model
python train_model.py

🎥 Run Emotion Detection
python emotion_detection.py


Press 'q' or ESC to exit the webcam window.

🎯 Results

Training Accuracy: ~75%

Validation Accuracy: ~70%

Real-time emotion detection via webcam

🔮 Future Improvements

Add support for 7+ emotions

Deploy as a web app using Streamlit

Improve accuracy using deeper CNN models

Add probability confidence bar visualization