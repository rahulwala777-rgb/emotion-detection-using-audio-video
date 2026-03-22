from setuptools import setup, find_packages

setup(
    name="mini_proj",  # Replace with your project name
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "opencv-python",
        "sounddevice",
        "librosa",
        "tensorflow",
        "keras",
        "scikit-learn",
        "mediapipe",
        "tk",
        "joblib"
    ],
    python_requires='>=3.8',
    description="A description of your project",
    author="Your Name",
)
