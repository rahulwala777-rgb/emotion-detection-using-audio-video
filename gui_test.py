import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import numpy as np
import sounddevice as sd
import cv2
from tensorflow.keras.models import load_model
import joblib

# ------------------- Load Models -------------------
# Update paths as needed
try:
    audio_model = joblib.load("models/audio_model_final.pkl")
    audio_label_encoder = joblib.load("models/audio_label_encoder_final.pkl")
    scaler = joblib.load("models/audio_scaler_final.pkl")
    video_model = load_model("models/video_model_final.h5")
except Exception as e:
    print("Error loading models:", e)
    audio_model = audio_label_encoder = scaler = video_model = None

EMOTIONS = ['happy', 'disgust', 'fear', 'angry', 'neutral', 'sad', 'surprise']

# ------------------- Audio / Video Functions -------------------
def record_audio(duration=4, sr=16000):
    status_label.config(text="Recording audio...")
    root.update_idletasks()
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    return audio.flatten()

def record_video(num_frames=20):
    status_label.config(text="Capturing video...")
    root.update_idletasks()
    cap = cv2.VideoCapture(0)
    frames = []
    count = 0
    while count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        count += 1
    cap.release()
    cv2.destroyAllWindows()
    return frames

def predict_video_emotion(frames):
    frame_preds = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48, 48)) / 255.0
        face = np.expand_dims(face, axis=(0, -1))
        pred = video_model.predict(face, verbose=0)
        frame_preds.append(pred[0])
    if frame_preds:
        avg_pred = np.mean(np.array(frame_preds), axis=0)
    else:
        avg_pred = np.zeros(len(EMOTIONS))
    label_idx = np.argmax(avg_pred)
    return EMOTIONS[label_idx]

# ------------------- Main Prediction Thread -------------------
def run_prediction():
    try:
        progress['value'] = 0
        # 1. Record Audio
        audio = record_audio(duration=4)
        progress['value'] = 20
        root.update_idletasks()

        # 2. Record Video
        frames = record_video(num_frames=20)
        progress['value'] = 50
        root.update_idletasks()

        # 3. Predict Audio Emotion
        from utils.audio_features import extract_audio_features  # make sure you have this
        audio_feat = extract_audio_features(audio, include_delta=True)
        audio_feat_scaled = scaler.transform(audio_feat.reshape(1, -1))
        audio_pred = audio_model.predict(audio_feat_scaled)
        audio_emotion = audio_label_encoder.inverse_transform(audio_pred)[0]
        progress['value'] = 70
        root.update_idletasks()

        # 4. Predict Video Emotion
        video_emotion = predict_video_emotion(frames)
        progress['value'] = 90
        root.update_idletasks()

        # 5. Display Results
        emotion_label.config(text=f"Audio: {audio_emotion} | Video: {video_emotion}")
        status_label.config(text="Prediction Done!")
        progress['value'] = 100
        root.update_idletasks()
    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))
        status_label.config(text="Error occurred")
        emotion_label.config(text="")

def start_task():
    stop_flag[0] = False
    threading.Thread(target=run_prediction, daemon=True).start()

def stop_task():
    stop_flag[0] = True
    status_label.config(text="Stopped")
    emotion_label.config(text="")

# ------------------- GUI Setup -------------------
root = tk.Tk()
root.title("🎭 Audio-Video Emotion Recognition")
root.geometry("720x650")
root.configure(bg="#2c2f33")

title_label = tk.Label(root, text="🎭 Audio-Video Emotion Recognition",
                       font=("Helvetica", 20, "bold"), bg="#2c2f33", fg="#ffffff")
title_label.pack(pady=15)

status_label = tk.Label(root, text="Press Start to Begin",
                        font=("Helvetica", 14), fg="#ffffff", bg="#2c2f33")
status_label.pack(pady=10)

emotion_label = tk.Label(root, text="", font=("Helvetica", 16, "bold"),
                         fg="#ffcc00", bg="#2c2f33")
emotion_label.pack(pady=15)

progress = ttk.Progressbar(root, orient=tk.HORIZONTAL, length=500, mode='determinate')
progress.pack(pady=15)

# Preview box (optional live webcam later)
preview_label = tk.Label(root, bg="#000000", width=50, height=15, relief="sunken", bd=2)
preview_label.pack(pady=15)

button_frame = tk.Frame(root, bg="#2c2f33")
button_frame.pack(pady=20)

start_btn = tk.Button(button_frame, text="▶ Start", bg="#7289da", fg="white", width=12,
                      command=start_task)
start_btn.pack(side="left", padx=10)

stop_btn = tk.Button(button_frame, text="⏹ Stop", bg="#99aab5", fg="black", width=12,
                     command=stop_task)
stop_btn.pack(side="left", padx=10)

stop_flag = [False]

root.mainloop()
