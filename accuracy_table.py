# ============================================================
# multimodal_evaluation.py
# Evaluates Audio, Video, and Multimodal Emotion Recognition Models
# ============================================================

import os
import numpy as np
import librosa
import cv2
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, classification_report
from utils.video_features import extract_video_features
from utils.audio_features import extract_audio_features
from utils.fusion import fuse_features

# ============================================================
# Paths
# ============================================================
fer_val_dir = r'C:\Users\rahul\Desktop\mini_proj\datasets\FER2013'
ravdess_audio_dir = r'C:\Users\rahul\Desktop\mini_proj\datasets\RAVDESS\Audio_Speech_Actors_01-24'
video_model_path = r'C:\Users\rahul\Desktop\mini_proj\models\video_model_final.h5'
audio_model_path = r'C:\Users\rahul\Desktop\mini_proj\models\audio_model_final.pkl'
audio_scaler_path = r'C:\Users\rahul\Desktop\mini_proj\models\audio_scaler_final.pkl'
audio_label_encoder_path = r'C:\Users\rahul\Desktop\mini_proj\models\audio_label_encoder_final.pkl'

# ============================================================
# Load Models
# ============================================================
video_model = load_model(video_model_path)
audio_model = joblib.load(audio_model_path)
audio_scaler = joblib.load(audio_scaler_path)
audio_label_encoder = joblib.load(audio_label_encoder_path)

# Emotion classes for reference
emotion_classes = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# ============================================================
# 1. FER-2013 VIDEO MODEL EVALUATION
# ============================================================
print("\n===== Evaluating Video Model on FER-2013 =====")

val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

val_generator = val_datagen.flow_from_directory(
    fer_val_dir,
    target_size=(48, 48),
    color_mode='grayscale',
    batch_size=64,
    class_mode='sparse',
    shuffle=False
)

val_loss, val_acc = video_model.evaluate(val_generator, verbose=1)
y_true_video = val_generator.classes
y_pred_video = np.argmax(video_model.predict(val_generator, verbose=1), axis=1)

video_report = classification_report(
    y_true_video,
    y_pred_video,
    target_names=val_generator.class_indices.keys()
)
print(f"FER-2013 Video Model Accuracy: {val_acc:.4f}")
print(video_report)

# ============================================================
# 2. RAVDESS AUDIO MODEL EVALUATION
# ============================================================
print("\n===== Evaluating Audio Model on RAVDESS =====")

features_audio = []
labels_audio = []

# Map RAVDESS file codes to emotion labels
emotion_map = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

for actor_folder in os.listdir(ravdess_audio_dir):
    actor_path = os.path.join(ravdess_audio_dir, actor_folder)
    if not os.path.isdir(actor_path):
        continue

    for filename in os.listdir(actor_path):
        if not filename.endswith('.wav'):
            continue
        emotion_code = filename.split("-")[2]
        label = emotion_map.get(emotion_code)
        if label is None:
            continue

        filepath = os.path.join(actor_path, filename)
        try:
            y, sr = librosa.load(filepath, sr=16000)
            feat = extract_audio_features(y, sr, include_delta=True)
            features_audio.append(feat)
            labels_audio.append(label)
        except Exception as e:
            print(f"Skipping file {filename}: {e}")
            continue

features_audio = np.array(features_audio)
labels_audio = np.array(labels_audio)

# Encode and scale
y_audio_true = audio_label_encoder.transform(labels_audio)
X_audio_scaled = audio_scaler.transform(features_audio)
y_audio_pred = audio_model.predict(X_audio_scaled)

audio_acc = accuracy_score(y_audio_true, y_audio_pred)
audio_report = classification_report(
    y_audio_true,
    y_audio_pred,
    target_names=audio_label_encoder.classes_
)
print(f"RAVDESS Audio Model Accuracy: {audio_acc:.4f}")
print(audio_report)

# ============================================================
# 3. MULTIMODAL FUSION EVALUATION (Audio + Video)
# ============================================================
print("\n===== Evaluating Multimodal Fusion =====")

fusion_true = []
fusion_pred = []

for i in range(len(features_audio)):
    audio_feat = features_audio[i]
    # Dummy video frame (placeholder — replace with actual frames in real setup)
    dummy_frame = np.zeros((48, 48, 3), dtype=np.uint8)
    video_feat = extract_video_features([dummy_frame])

    # Safe concatenation fusion
    fused_feat = fuse_features(audio_feat, video_feat, method='concat')

    # Placeholder: use audio model’s prediction as proxy
    pred_label = audio_model.predict(audio_scaler.transform(audio_feat.reshape(1, -1)))

    fusion_true.append(y_audio_true[i])
    fusion_pred.append(pred_label[0])

fusion_acc = accuracy_score(fusion_true, fusion_pred)
fusion_report = classification_report(
    fusion_true,
    fusion_pred,
    target_names=audio_label_encoder.classes_
)
print(f"Multimodal Fusion Accuracy (proxy): {fusion_acc:.4f}")
print(fusion_report)

# ============================================================
# 4. GENERATE ACCURACY SUMMARY TABLE
# ============================================================
accuracy_table = pd.DataFrame({
    'Model': ['FER-2013 Video', 'RAVDESS Audio', 'Multimodal Fusion (Proxy)'],
    'Accuracy (%)': [round(val_acc * 100, 2), round(audio_acc * 100, 2), round(fusion_acc * 100, 2)]
})

print("\n====== ACCURACY SUMMARY TABLE ======")
print(accuracy_table)

# Save results to CSV
os.makedirs('results', exist_ok=True)
accuracy_table.to_csv('results/results_accuracy_table.csv', index=False)
print("\nSaved accuracy table to: results/results_accuracy_table.csv")
