import numpy as np
import joblib
import sounddevice as sd
import cv2
from tensorflow.keras.models import load_model
from tkinter import Tk, Label, Button

from utils.audio_features import extract_audio_features
from utils.fusion import fuse_features

# ------------------- Load models -------------------
audio_model = joblib.load("models/audio_model_final.pkl")
audio_label_encoder = joblib.load("models/audio_label_encoder_final.pkl")
scaler = joblib.load('models/audio_scaler_final.pkl')  # make sure you saved this during training

video_model = load_model("models/video_model_final.h5")

# Video emotion labels (order must match video_model training)
EMOTIONS = ['happy', 'disgust', 'fear', 'angry', 'neutral', 'sad', 'surprise']

# ------------------- Tkinter GUI -------------------
root = Tk()
root.title("Audio-Video Emotion Recognition")
# label = Label(root, text="Press Predict", font=("Helvetica", 16))
label = Label(root, text="Click button to predict emotion", font=("Arial", 14))
label.pack(pady=20)
# button = Button(root, text="Predict Emotion")
button = Button(root, text="Predict Emotion", font=("Arial", 12))
button.pack(pady=20)

# ------------------- Audio capture -------------------
def record_audio(duration=5, sr=16000):
    """Record audio for `duration` seconds."""
    print("Recording audio...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    return audio.flatten()

# ------------------- Video capture -------------------
def record_video(num_frames=30):
    """Capture `num_frames` from webcam."""
    print("Capturing video...")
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

# ------------------- Video prediction -------------------
def predict_video_emotion(frames):
    """
    Predict emotion from multiple frames using CNN.
    Returns: emotion label and embedding vector (average across frames)
    """
    frame_preds = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48, 48)) / 255.0
        face = np.expand_dims(face, axis=(0, -1))  # (1,48,48,1)
        pred = video_model.predict(face, verbose=0)
        frame_preds.append(pred[0])
    if frame_preds:
        avg_pred = np.mean(np.array(frame_preds), axis=0)
    else:
        avg_pred = np.zeros(len(EMOTIONS))
    label_idx = np.argmax(avg_pred)
    return EMOTIONS[label_idx], avg_pred

# ------------------- Main prediction -------------------
def predict_emotion():
    try:
        # Record audio and video
        audio = record_audio(duration=5)
        frames = record_video(num_frames=30)

        # Extract audio features with delta & delta-delta
        audio_feat = extract_audio_features(audio, include_delta=True)  # updated in utils/audio_features.py
        audio_feat_scaled = scaler.transform(audio_feat.reshape(1, -1))

        # Audio prediction
        audio_pred = audio_model.predict(audio_feat_scaled)
        audio_emotion = audio_label_encoder.inverse_transform(audio_pred)[0]

        # Video prediction
        video_emotion, video_feat_vector = predict_video_emotion(frames)

        # ---------------- Fusion ----------------
        # Make embeddings same length
        min_len = min(len(audio_feat), len(video_feat_vector))
        audio_resized = audio_feat[:min_len]
        video_resized = video_feat_vector[:min_len]
        fused_feat = fuse_features(audio_resized, video_resized, alpha=0.5)

        # For training: save fused_feat for MLP / RandomForest fusion model
        # fused_feat can be fed to a classifier

        # Display results
        label.config(text=f"Audio: {audio_emotion}\nVideo: {video_emotion}")

    except Exception as e:
        label.config(text=f"Error: {str(e)}")
        print("Prediction error:", e)

button.config(command=predict_emotion)
root.mainloop()
