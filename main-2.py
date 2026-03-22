import joblib
from tensorflow.keras.models import load_model

from utils.audio_features import extract_audio_features
from utils.video_features import extract_video_features
from utils.fusion import fuse_features

audio_model = joblib.load('models/audio_model.pkl')
video_model = load_model('models/video_model.h5')

# label_encoder for audio, if you saved it
from sklearn.preprocessing import LabelEncoder
audio_label_encoder = joblib.load('models/audio_label_encoder.pkl')

# In your predict_emotion() function:
def predict_emotion():
    # Capture audio and video
    audio = capture_audio()
    frames = capture_video()
    audio_feat = extract_audio_features(audio)
    video_feat = extract_video_features(frames)

    # Predict from each model
    audio_pred = audio_model.predict([audio_feat])
    audio_emotion = audio_label_encoder.inverse_transform(audio_pred)[0]

    video_pred = video_model.predict(np.expand_dims(video_feat, axis=(0, -1)))
    video_emotion = EMOTIONS[np.argmax(video_pred[0])]

    # Fusion: weighted vote or embedding fusion
    fused_feat = fuse_features(audio_feat, video_feat, alpha=0.5)
    # You can train a small classifier on fused_feats, or use majority voting

    # Show results
    label.config(text=f"Audio: {audio_emotion}\nVideo: {video_emotion}")
