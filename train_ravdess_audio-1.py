import os
import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from utils.audio_features import extract_audio_features

# ✅ Correct absolute path
audio_root = r'C:\Users\rahul\Desktop\mini_proj\datasets\RAVDESS\Audio_Speech_Actors_01-24'

emotion_map = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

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

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)
joblib.dump(label_encoder, r'C:\Users\rahul\Desktop\mini_proj\models\audio_label_encoder.pkl')

X_train, X_val, y_train, y_val = train_test_split(
    features, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

val_acc = clf.score(X_val, y_val)
print(f"Validation accuracy: {val_acc*100:.2f}%")

joblib.dump(clf, r'C:\Users\rahul\Desktop\mini_proj\models\audio_model.pkl')
