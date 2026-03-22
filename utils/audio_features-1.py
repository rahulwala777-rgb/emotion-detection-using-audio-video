import librosa
import numpy as np

def extract_audio_features(audio, sr=16000):
    """
    Extract MFCC + Chroma + Spectral Contrast from audio
    audio: 1D numpy array
    sr: sample rate
    """
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfccs = np.mean(mfccs.T, axis=0)
    
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    chroma = np.mean(chroma.T, axis=0)
    
    spec_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    spec_contrast = np.mean(spec_contrast.T, axis=0)
    
    features = np.concatenate([mfccs, chroma, spec_contrast])
    return features
