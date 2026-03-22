import numpy as np

def fuse_features(audio_feat, video_feat, alpha=0.5):
    """
    Weighted fusion of audio + video embeddings
    """
    # Normalize features
    audio_feat = audio_feat / np.linalg.norm(audio_feat) if np.linalg.norm(audio_feat)!=0 else audio_feat
    video_feat = video_feat / np.linalg.norm(video_feat) if np.linalg.norm(video_feat)!=0 else video_feat
    
    fused = alpha * audio_feat + (1 - alpha) * video_feat
    return fused

