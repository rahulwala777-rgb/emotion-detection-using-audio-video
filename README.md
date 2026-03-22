# emotion-detection-using-audio-video
Emotion recognition using audio and video inputs with real-time prediction and a simple GUI.

Here is a detailed README.md file tailored for your mini multimodal emotion detection project that includes all relevant info about dataset usage, dependencies, and instructions to run the project:

```markdown
# Multimodal Emotion Detection Mini Project

This project performs emotion detection by combining audio and video inputs using pretrained models and simple fusion. It captures live webcam video and microphone audio, extracts features, fuses them, and predicts emotions with a minimal GUI.

---

## Project Structure

```
MultimodalEmotionDetection/
│
├── main.py                    # Runs GUI + input capture
├── models/
│   ├── audio_model.pkl        # Pretrained audio classifier (RandomForest/SVM)
│   └── video_model.h5         # Pretrained FER CNN model (trained on FER-2013)
├── utils/
│   ├── audio_features.py      # Extract audio features (MFCC, chroma, etc.)
│   ├── video_features.py      # Extract video features (FER CNN embeddings)
│   └── fusion.py              # Weighted fusion of audio + video features
├── datasets/                  # Place your downloaded datasets here
│   ├── FER-2013/              # FER-2013 facial expression dataset (for video model training/fine-tuning)
│   ├── RAVDESS/               # RAVDESS audio-video emotion dataset (for audio & multimodal training)
│   └── CREMA-D/               # CREMA-D audio-video dataset (alternative multimodal dataset)
├── requirements.txt
└── README.md
```

---

## Datasets

### Used Datasets

- **FER-2013**  
  Contains grayscale face images labeled with emotions. Used for training/fine-tuning the facial expression CNN (`video_model.h5`).  
  Download link: [FER-2013 Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

- **RAVDESS**  
  Audio and video recordings of actors expressing emotions. Used for training the audio model and multimodal fusion experiments.  
  Download link: [RAVDESS Kaggle](https://www.kaggle.com/datasets/alenken/multimodal-emotion-recognition-ravdess)

- **CREMA-D**  
  Alternative audio-video emotion dataset, with short clips for emotion classification.  
  Download link: [CREMA-D Kaggle](https://www.kaggle.com/datasets/ejlok1/cremad)

### Dataset Usage

- Place the extracted folders inside the `datasets/` directory in your project root.
- Preprocess audio and video separately for feature extraction using the scripts.
- Train or fine-tune your models on aligned audio and video emotion data if desired.
- For this mini project, pretrained models are enough to demonstrate multimodal fusion with live input.

---

## Requirements

Install required libraries using:

```
pip install -r requirements.txt
```

Minimum important libraries: `numpy`, `opencv-python`, `sounddevice`, `librosa`, `tensorflow`, `keras`, `scikit-learn`, `mediapipe`, `tk`, `joblib`

---

## Running the Project

1. Make sure your webcam and microphone are working.
2. Run the main GUI application:

```
python main.py
```

3. Click "Start Detection" to capture 3 seconds of audio and video.
4. View predicted emotion and confidence on the GUI label.

---

## Notes

- Current prediction is a demo with random emotion selection; replace with your trained classifiers for real predictions.
- Audio features extracted: MFCC, chroma, spectral contrast.
- Video features extracted using FER CNN pretrained on FER-2013 images.
- Fusion of audio and video features is done by weighted average (alpha=0.5).
- Emotion classes supported: Angry, Happy, Sad, Neutral (can be expanded).
- This setup is designed for small-scale experiments and runs comfortably on a laptop without GPU.

---

## References

- FER-2013 dataset: [Kaggle - FER-2013](https://www.kaggle.com/datasets/msambare/fer2013)
- RAVDESS dataset: [Kaggle - RAVDESS](https://www.kaggle.com/datasets/alenken/multimodal-emotion-recognition-ravdess)
- CREMA-D dataset: [Kaggle - CREMA-D](https://www.kaggle.com/datasets/ejlok1/cremad)

---

For questions or contributions, please contact the project maintainer.

```

This README ensures you have dataset folders placed properly, installation instructions, usage notes, and links to the datasets you added. It guides you to run the project seamlessly on your laptop with the code files you set up. Let me know if you want help writing training scripts for the models or feature extraction for your datasets!

[1](https://github.com/ankurbhatia24/MULTIMODAL-EMOTION-RECOGNITION)
[2](https://huggingface.co/spaces/Pradheep1647/multi-modal-emotion-recognition/blob/162ff97eff0ac881fdb77037246f1c6acdb25c7c/README.md)
[3](https://www.nature.com/articles/s41597-024-03676-4)
[4](https://arxiv.org/html/2504.18969v1)
[5](https://slogix.in/machine-learning/projects-in-multimodal-emotion-recognition/)
[6](https://arxiv.org/html/2503.16584v1)
[7](https://www.kaggle.com/code/aradhanapratap/emotion-detection-using-multimodal-ai)
[8](https://www.cfilt.iitb.ac.in/resources/surveys/2022/apoorva_emotion_in_sarcasm_survey_27jun22.pdf)