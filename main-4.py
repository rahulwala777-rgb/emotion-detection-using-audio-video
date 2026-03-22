import numpy as np
import joblib
import sounddevice as sd
import cv2
import threading
import time
from tensorflow.keras.models import load_model
from tkinter import *
from tkinter import messagebox, ttk
from PIL import Image, ImageTk

from utils.audio_features import extract_audio_features
from utils.fusion import fuse_features

# ------------------- Load models -------------------
audio_model = joblib.load("models/audio_model_final.pkl")
audio_label_encoder = joblib.load("models/audio_label_encoder_final.pkl")
scaler = joblib.load("models/audio_scaler_final.pkl")
video_model = load_model("models/video_model_final.h5")

EMOTIONS = ['happy', 'disgust', 'fear', 'angry', 'neutral', 'sad', 'surprise']

# ------------------- GUI Setup -------------------
root = Tk()
root.title("🎭 Audio-Video Emotion Recognition")
root.geometry("720x650")
root.configure(bg="#2c2f33")

style = ttk.Style()
style.theme_use("clam")
style.configure("TButton", font=("Helvetica", 13, "bold"), padding=8, background="#7289da", foreground="white")
style.map("TButton", background=[("active", "#5b6eae")])
style.configure("TLabel", background="#2c2f33", foreground="white", font=("Helvetica", 14))

# ------------------- GUI Widgets -------------------
# 1. Title
title_label = Label(root, text="🎭 Audio-Video Emotion Recognition",
                    font=("Helvetica", 20, "bold"), bg="#2c2f33", fg="#ffffff")
title_label.pack(pady=15)
# 2. Status
status_label = Label(root, text="Press Start to Begin",
                     font=("Helvetica", 14), fg="#ffffff", bg="#2c2f33")
status_label.pack(pady=10)
# 3. Emotion label
emotion_label = Label(root, text="", font=("Helvetica", 16, "bold"),
                      fg="#ffcc00", bg="#2c2f33")
emotion_label.pack(pady=15)
# 4. Buttons frame

# Buttons frame (with solid background)
button_frame = Frame(root, bg="#2c2f33")
button_frame.pack(pady=30)

def on_hover(e):
    e.widget.config(bg="#5b6eae")

def on_leave(e):
    e.widget.config(bg="#7289da")

start_btn = Button(
    button_frame,
    text="▶ Start",
    font=("Helvetica", 13, "bold"),
    bg="#7289da",
    fg="white",
    activebackground="#5b6eae",
    activeforeground="white",
    relief="raised",
    width=12,
    command=lambda: predict_emotion()
)
start_btn.grid(row=0, column=0, padx=20, pady=10)

stop_btn = Button(
    button_frame,
    text="⏹ Stop",
    font=("Helvetica", 13, "bold"),
    bg="#99aab5",
    fg="black",
    activebackground="#7289da",
    activeforeground="white",
    relief="raised",
    width=12,
    state=DISABLED,
    command=lambda: stop_prediction()
)
stop_btn.grid(row=0, column=1, padx=20, pady=10)

for btn in [start_btn, stop_btn]:
    btn.bind("<Enter>", on_hover)
    btn.bind("<Leave>", on_leave)

# 5. Progress bar
# Progress bar frame (isolated)
progress_frame = Frame(root, bg="#2c2f33")
progress_frame.pack(pady=10)
progress = ttk.Progressbar(progress_frame, orient=HORIZONTAL,
                           length=400, mode='determinate')
progress.pack()
# 6. Video preview box (larger)
# Camera preview section
preview_label = Label(root, bg="#000000", width=200, height=150, relief="sunken", bd=2)
preview_label.pack(pady=15)
# Stop flag
stop_flag = [False]

root.update_idletasks()
    

# ------------------- Functions -------------------
def update_status(msg):
    """Update the status label text."""
    status_label.config(text=msg)
    root.update_idletasks()

def show_error(msg):
    messagebox.showerror("Error", msg)

def record_audio(duration=4, sr=16000):
    update_status("🎙 Recording audio...")
    progress['value'] = 20
    root.update_idletasks()
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    update_status("✅ Audio recording complete.")
    progress['value'] = 40
    return audio.flatten()

def record_video(num_frames=20):
    update_status("📸 Capturing video...")
    cap = cv2.VideoCapture(0)
    frames = []
    count = 0

    while count < num_frames and not stop_flag:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

        # Display camera preview
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2.resize(rgb_frame, (320, 240)))
        imgtk = ImageTk.PhotoImage(image=img)
        preview_label.imgtk = imgtk
        preview_label.configure(image=imgtk)
        preview_label.update()

        count += 1

    cap.release()
    cv2.destroyAllWindows()
    progress['value'] = 60
    update_status("✅ Video capture complete.")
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
    return EMOTIONS[label_idx], avg_pred

def predict_emotion():
    global stop_flag
    stop_flag = False

    def task():
        try:
            start_btn.config(state=DISABLED)
            stop_btn.config(state=NORMAL)
            emotion_label.config(text="")
            progress['value'] = 0

            # Record audio & video
            audio = record_audio(duration=4)
            if stop_flag:
                update_status("⏹ Stopped by user.")
                return

            frames = record_video(num_frames=20)
            if stop_flag:
                update_status("⏹ Stopped by user.")
                return

            update_status("🔍 Extracting features...")
            audio_feat = extract_audio_features(audio, include_delta=True)
            audio_feat_scaled = scaler.transform(audio_feat.reshape(1, -1))
            progress['value'] = 70

            # Predictions
            audio_pred = audio_model.predict(audio_feat_scaled)
            audio_emotion = audio_label_encoder.inverse_transform(audio_pred)[0]

            video_emotion, video_feat_vector = predict_video_emotion(frames)
            progress['value'] = 90

            # Fusion
            min_len = min(len(audio_feat), len(video_feat_vector))
            audio_resized = audio_feat[:min_len]
            video_resized = video_feat_vector[:min_len]
            fused_feat = fuse_features(audio_resized, video_resized, alpha=0.5)

            # Display results
            final_text = f"🎧 Audio Emotion: {audio_emotion}\n🎥 Video Emotion: {video_emotion}"
            emotion_label.config(text=final_text)
            update_status("✅ Prediction complete.")
            progress['value'] = 100

        except Exception as e:
            update_status("❌ Error occurred.")
            show_error(str(e))
            print("Prediction error:", e)
        finally:
            start_btn.config(state=NORMAL)
            stop_btn.config(state=DISABLED)

    threading.Thread(target=task).start()

def stop_prediction():
    global stop_flag
    stop_flag = True
    update_status("⏹ Stopping process...")
    progress['value'] = 0

start_btn.config(command=predict_emotion)
stop_btn.config(command=stop_prediction, state=DISABLED)

# ------------------- Mainloop -------------------
root.mainloop()
