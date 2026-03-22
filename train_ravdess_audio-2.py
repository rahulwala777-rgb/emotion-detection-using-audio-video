import os
import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from utils.audio_features import extract_audio_features

# -------------------------------
# ✅ Dataset Path
# -------------------------------
audio_root = r'C:\Users\rahul\Desktop\mini_proj\datasets\RAVDESS\Audio_Speech_Actors_01-24'

# -------------------------------
# ✅ Emotion Mapping
# -------------------------------
emotion_map = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

# -------------------------------
# ✅ Extract Features
# -------------------------------
features = []
labels = []

for actor_folder in os.listdir(audio_root):
    actor_path = os.path.join(audio_root, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for filename in os.listdir(actor_path):
        if filename.endswith('.wav'):
            emotion_code = filename.split("-")[2]
            label = emotion_map.get(emotion_code)
            if label is None:
                continue
            filepath = os.path.join(actor_path, filename)
            try:
                y, sr = librosa.load(filepath, sr=16000)
                feat = extract_audio_features(y, sr)
                features.append(feat)
                labels.append(label)
            except Exception as e:
                print(f"Problem processing {filepath}: {e}")

features = np.array(features)
labels = np.array(labels)

# -------------------------------
# ✅ Encode Labels
# -------------------------------
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)
joblib.dump(label_encoder, r'C:\Users\rahul\Desktop\mini_proj\models\audio_label_encoder_final.pkl')

# -------------------------------
# ✅ Feature Normalization
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
joblib.dump(scaler, r'C:\Users\rahul\Desktop\mini_proj\models\audio_scaler.pkl')

# -------------------------------
# ✅ Train/Test Split
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# ✅ Train Random Forest (Tuned)
# -------------------------------
clf = RandomForestClassifier(
    n_estimators=500,   # more trees
    max_depth=None,     # allow deeper trees
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train, y_train)

# -------------------------------
# ✅ Evaluate
# -------------------------------
val_acc = clf.score(X_val, y_val)
print(f"Validation accuracy: {val_acc*100:.2f}%")

# -------------------------------
# ✅ Save Model
# -------------------------------
joblib.dump(clf, r'C:\Users\rahul\Desktop\mini_proj\models\audio_model_final.pkl')
print("Audio model training complete and saved!")
