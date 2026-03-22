import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load pretrained FER CNN model
video_model = load_model("models/video_model_final.h5")

def extract_video_features(frames):
    """
    Extract facial emotion embedding from multiple frames
    frames: list of OpenCV frames (BGR)
    """
    embeddings = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48,48)) / 255.0  # FER-2013 input
        face = np.expand_dims(face, axis=(0,-1))
        emb = video_model.predict(face)[0]
        embeddings.append(emb)
    
    # Average embedding across frames
    if embeddings:
        avg_emb = np.mean(np.array(embeddings), axis=0)
    else:
        avg_emb = np.zeros(video_model.output_shape[1])
    return avg_emb
