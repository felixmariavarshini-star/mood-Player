# Mood Player 

Emotion-Based Song Recommendation System using Facial Emotion Recognition and Machine Learning.

## Overview

Mood Player detects a user's facial emotion in real time and recommends songs accordingly. The system combines computer vision, deep learning, and a GUI-based music recommendation interface.

## Features

* Real-time facial emotion detection
* Emotion-based song recommendation
* Interactive GUI using Tkinter
* Facial detection using Haar Cascades
* CNN-based emotion classification
* Stable recommendation using rolling prediction buffer

## Technologies Used

* Python
* TensorFlow
* OpenCV
* Tkinter
* Pandas
* NumPy

## Project Structure

* `main.py` → Main application logic
* `gui_main.py` → GUI interface
* `emotion_model.h5` → Trained emotion detection model
* `songs.csv` → Music recommendation dataset
* `Analysis_and_Results.md` → Detailed evaluation and discussion

## Installation

Install dependencies:

```bash
pip install tensorflow opencv-python pandas pillow numpy matplotlib
```

Run the application:

```bash
python gui_main.py
```

## Output

The application:

1. Detects user emotion through webcam
2. Predicts emotion using CNN
3. Recommends songs dynamically

## Future Improvements

* Balanced music dataset
* More emotion categories
* Online music integration
* Improved recommendation engine
