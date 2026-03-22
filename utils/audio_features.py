import librosa
import numpy as np

def extract_audio_features(audio, sr=16000, include_delta=False):
    """
    Extract MFCC + Chroma + Spectral Contrast features from audio.
    Optionally include delta and delta-delta features for temporal dynamics.
    """
    # Basic features
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    spec_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)

    # Mean across time frames
    mfccs_mean = np.mean(mfccs.T, axis=0)
    chroma_mean = np.mean(chroma.T, axis=0)
    spec_contrast_mean = np.mean(spec_contrast.T, axis=0)

    features = [mfccs_mean, chroma_mean, spec_contrast_mean]

    # Include delta features
    if include_delta:
        mfccs_delta = np.mean(librosa.feature.delta(mfccs).T, axis=0)
        mfccs_delta2 = np.mean(librosa.feature.delta(mfccs, order=2).T, axis=0)
        features.extend([mfccs_delta, mfccs_delta2])

    return np.concatenate(features)
