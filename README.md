# Sign Language Recognition

Real-time ASL alphabet recognition using a webcam.

## Tech Stack
Python, MediaPipe, Random Forest

## How it works
1. Hand landmarks are extracted with MediaPipe.
2. A Random Forest model is trained on them (98% test accuracy on the dataset).
3. The webcam feed is used for live prediction (accuracy still being improved).

## Run
Install the libraries, then run:
extract_landmarks.py, train_asl.py, predict_asl_live.py
(Dataset and model file are not included.)
