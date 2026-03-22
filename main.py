import numpy as np
import joblib
import cv2
import sounddevice as sd
from tensorflow.keras.models import load_model
from tkinter import Tk, Label, Button
from utils.audio_features import extract_audio_features
from utils.video_features import extract_video_features
from utils.fusion import fuse_features

# -------------------------------
# ✅ Load Models and Scalers
# -------------------------------
audio_model = joblib.load('models/audio_model_final.pkl')
audio_label_encoder = joblib.load('models/audio_label_encoder_final.pkl')
scaler = joblib.load('models/audio_scaler.pkl')  # make sure you saved this during training
video_model = load_model('models/video_model_final.h5')

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # adjust as needed

# -------------------------------
# ✅ Audio/Video Capture Functions
# -------------------------------

AUDIO_DURATION = 3  # seconds
SR = 16000  # sample rate
VIDEO_DURATION = 3  # seconds
VIDEO_FPS = 10  # frames per second

def capture_audio():
    print("Recording audio...")
    audio = sd.rec(int(AUDIO_DURATION * SR), samplerate=SR, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    return audio

def capture_video():
    print("Capturing video...")
    cap = cv2.VideoCapture(0)
    frames = []
    frame_count = int(VIDEO_DURATION * VIDEO_FPS)

    for _ in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            continue
        frames.append(frame)
        cv2.waitKey(int(1000 / VIDEO_FPS))  # wait for next frame

    cap.release()
    return frames

# -------------------------------
# ✅ Predict Emotion
# -------------------------------
def predict_emotion():
    audio = capture_audio()
    frames = capture_video()
    
    if audio is None or frames is None or len(frames) == 0:
        label.config(text="Audio or video capture failed!")
        return

    # --- Audio Features ---
    audio_feat = extract_audio_features(audio)
    audio_feat_scaled = scaler.transform(audio_feat.reshape(1, -1))
    audio_pred = audio_model.predict(audio_feat_scaled)
    
    if hasattr(audio_pred[0], '__len__'):  # if model outputs probabilities
        audio_class = np.argmax(audio_pred, axis=1)
    else:
        audio_class = audio_pred
    audio_emotion = audio_label_encoder.inverse_transform(audio_class)[0]

    # --- Video Features ---
    video_feat = extract_video_features(frames)
    video_feat_input = np.expand_dims(video_feat, axis=(0, -1))
    video_pred = video_model.predict(video_feat_input)
    video_emotion = EMOTIONS[np.argmax(video_pred[0])]

    # --- Fusion ---
    fused_feat = fuse_features(audio_feat, video_feat, alpha=0.5)

    # --- Show Results ---
    label.config(text=f"Audio: {audio_emotion}\nVideo: {video_emotion}")

# -------------------------------
# ✅ Tkinter GUI
# -------------------------------
root = Tk()
root.title("Audio-Video Emotion Recognition")

label = Label(root, text="Click button to predict emotion", font=("Arial", 14))
label.pack(pady=20)

button = Button(root, text="Predict Emotion", command=predict_emotion, font=("Arial", 12))
button.pack(pady=10)

root.mainloop()
