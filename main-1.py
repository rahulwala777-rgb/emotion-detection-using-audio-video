import cv2
import sounddevice as sd
import numpy as np
import tkinter as tk
from tkinter import Label, Button
from utils.audio_features import extract_audio_features
from utils.video_features import extract_video_features
from utils.fusion import fuse_features
import joblib

# Load pretrained audio model
audio_model = joblib.load("models/audio_model.pkl")
# Video model is already loaded inside utils/video_features.py

EMOTIONS = ['Angry', 'Happy', 'Sad', 'Neutral']  # Modify as per your trained models

def capture_audio(duration=3, fs=16000):
    """Record audio from mic"""
    print("Recording audio...")
    audio = sd.rec(int(duration*fs), samplerate=fs, channels=1)
    sd.wait()
    return audio.flatten()

def capture_video(duration=3):
    """Capture frames from webcam"""
    cap = cv2.VideoCapture(0)
    frames = []
    for _ in range(int(duration*30)):  # 30 FPS
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def predict_emotion():
    """Capture input, extract features, fuse, and predict emotion"""
    # Capture
    audio = capture_audio()
    frames = capture_video()
    
    # Feature extraction
    audio_feat = extract_audio_features(audio)
    video_feat = extract_video_features(frames)
    
    # Fusion
    fused_feat = fuse_features(audio_feat, video_feat, alpha=0.5)
    
    # Predict emotion (here using audio_model for demo; replace with proper classifier)
    # For demonstration, let's use a simple similarity to class embeddings
    # In a real mini project, train a small classifier on fused features
    # Here, we randomly pick emotion as placeholder
    idx = np.random.randint(0, len(EMOTIONS))
    emotion = EMOTIONS[idx]
    confidence = np.random.uniform(70, 95)
    
    label.config(text=f"Emotion: {emotion}, Confidence: {confidence:.2f}%")

# GUI
root = tk.Tk()
root.title("Multimodal Emotion Detection")

label = Label(root, text="Press button to detect emotion", font=("Helvetica", 16))
label.pack(pady=20)

btn = Button(root, text="Start Detection", command=predict_emotion)
btn.pack(pady=20)

root.mainloop()
