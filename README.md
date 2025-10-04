# Real-Time Face Emotion Recognition 😄😢😡

A Python-based system that detects facial emotions in real-time using **computer vision** and **deep learning**.  
It can identify 7 emotions from live camera streams or static images: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**.

---

## Overview
This project uses a **Convolutional Neural Network (CNN)** trained on facial expression data to recognize emotions.  
OpenCV is used for **real-time video capture** and face detection with a **Haar Cascade Classifier**.

The system allows users to see their current emotional state reflected on the screen as they interact with the camera, either through **live video feed** or by **choosing an image** from their computer.

---

## Features
- Real-time emotion detection from live camera feed  
- Option to **choose an image** and detect emotions in it  
- Recognizes 7 emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise  
- Lightweight CNN model for efficient processing  
- Face detection using Haar Cascade for accurate ROI (Region of Interest)  

---

## Tech Stack
- **Language:** Python  
- **Libraries:**  
  - OpenCV (`cv2`) for video capture and face detection  
  - TensorFlow / Keras for CNN model  
  - NumPy, Pandas, Seaborn, Matplotlib for data processing and visualization  
- **Model Format:** `.h5` (Keras)  
- **Face Detection:** Haar Cascade Classifier (`haarcascade_frontalface_default.xml`)  

---

## Dataset
The CNN model is trained on the [Kaggle Face Expression Recognition Dataset](https://www.kaggle.com/datasets/jonathanoheix/face-expression-recognition-dataset).  
> **Note:** The dataset folder `images/` is not included in this repo due to size; download it from Kaggle to retrain the model if needed.

---

## Jupyter Notebook

A notebook (real-time-facial-emotion-classification-cnn-using-keras.ipynb) is included for training and testing the model, visualizing predictions, and experimenting with the dataset.

---

## Installation & Usage

1. Clone the repository:

git clone https://github.com/Akshat03-ai/Emotion-Recognition-System.git

2. Ensure the following files are in the project directory:

- model.h5 (pre-trained CNN model)

- haarcascade_frontalface_default.xml (Haar Cascade Classifier)

3. Install required dependencies:

pip install -r requirements.txt

4. Run the main script:

python main.py

5. Using the GUI:

- Click Live Video to detect emotions from your webcam in real-time.

- Click Choose Image to select any image from your computer and detect the emotion present in it.

---

### Screenshots

| Screenshot | Description |
|------------|-------------|
| ![home_ui](screenshots/ui.png) | Main GUI / Home interface |
| ![happy](screenshots/happy.png) | Emotion detected: Happy |
| ![sad](screenshots/sad.png) | Emotion detected: Sad |
| ![surprise](screenshots/surprise.png) | Emotion detected: Surprise |
| ![angry](screenshots/angry.png) | Emotion detected: Angry |
| ![neutral](screenshots/neutral.png) | Emotion detected: Neutral |
