import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk

import cv2
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import numpy as np


class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Detector")

        # Load Haarcascade and model
        self.face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        try:
            self.classifier = load_model('model.h5')
        except Exception as e:
            print(f"Error loading the model: {e}")
            self.root.destroy()
            return

        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

        # OpenCV setup
        self.cap = None  # VideoCapture object
        self.frame = None  # Current frame to display
        self.image_path = None  # Path of selected image

        # Tkinter setup
        self.label = tk.Label(root, text="Emotion Detector", font=('Papyrus', 30))
        self.label.pack()

        self.canvas = tk.Canvas(root)
        self.canvas.pack()

        # Buttons
        self.live_video_button = ttk.Button(root, text="Live Video", command=self.start_live_video)
        self.live_video_button.pack()

        self.choose_image_button = ttk.Button(root, text="Choose Image", command=self.choose_image)
        self.choose_image_button.pack()

        self.stop_button = ttk.Button(root, text="Stop", command=self.on_closing)
        self.stop_button.pack()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)  # Handle window closing event
        self.root.after(10, self.update)

    def on_closing(self):
        self.stop_emotion_detection()
        self.root.destroy()

    def update(self):
        """Update loop for live video feed only."""
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.detect_emotions(live=True)
                self.display_frame()
        self.root.after(10, self.update)

    def start_live_video(self):
        if self.cap is not None:
            self.cap.release()  # Release any existing VideoCapture
        self.cap = cv2.VideoCapture(0)
        self.image_path = None

    def choose_image(self):
        """Open a file dialog to select an image and display its emotion."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.image_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])

        if self.image_path:
            img_pil = Image.open(self.image_path).convert("RGB")
            self.frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            self.frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

            self.detect_emotions(live=False)
            self.display_frame()

    def detect_emotions(self, live=True):
        """Detect emotions in the current frame."""
        if self.frame is None:
            return

        gray = cv2.cvtColor(self.frame, cv2.COLOR_RGB2GRAY)
        faces = self.face_classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

            if np.sum([roi_gray]) != 0:
                roi = roi_gray.astype('float') / 255.0
                roi = img_to_array(roi)
                roi = np.expand_dims(roi, axis=0)

                prediction = self.classifier.predict(roi)[0]
                label = self.emotion_labels[prediction.argmax()]

                cv2.putText(
                    self.frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2
                )
                cv2.rectangle(self.frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        if not live:
            return  # Process static image only once

    def display_frame(self):
        img_tk = ImageTk.PhotoImage(Image.fromarray(self.frame))
        self.canvas.config(width=img_tk.width(), height=img_tk.height())
        self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
        self.canvas.image = img_tk

    def stop_emotion_detection(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.image_path = None


if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionApp(root)
    root.mainloop()
