import cv2
import numpy as np
import pandas as pd
import webbrowser
import time
import random
from collections import deque, Counter
from tensorflow.keras.models import load_model

# -------------------------
# LOAD DATASET
# -------------------------
songs_df = pd.read_csv("songs.csv")

songs_df = songs_df.dropna()
songs_df = songs_df.drop_duplicates()
songs_df['emotion'] = songs_df['emotion'].str.lower()

valid_emotions = ['happy', 'sad', 'angry', 'neutral', 'surprise', 'fear', 'disgust']
songs_df = songs_df[songs_df['emotion'].isin(valid_emotions)]

songs_df['song'] = songs_df['song'].str.strip()
songs_df['artist'] = songs_df['artist'].str.strip()

# -------------------------
# PREPROCESS DATASET (FAST LOOKUP)
# -------------------------
emotion_song_map = {}
for emotion in valid_emotions:
    emotion_song_map[emotion] = songs_df[songs_df['emotion'] == emotion].to_dict('records')

# -------------------------
# LOAD MODELS
# -------------------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
emotion_model = load_model("emotion_model.h5", compile=False)

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# -------------------------
# STATE VARIABLES
# -------------------------
emotion_buffer = deque(maxlen=25)
CONFIDENCE_THRESHOLD = 0.40  # Minimum probability to accept prediction
stable_emotion = None
current_emotion = None
song_options = []

last_refresh_time = 0
REFRESH_INTERVAL = 15   # refresh songs every 15 seconds even if emotion same

# -------------------------
# GET SONG OPTIONS (RANDOM & DIVERSE)
# -------------------------
def get_song_options(emotion, n=4):
    songs = emotion_song_map.get(emotion, [])

    # New Logic: For angry, also include sad and disgust
    if emotion == 'angry':
        songs += emotion_song_map.get('sad', [])
        songs += emotion_song_map.get('disgust', [])

    if not songs:
        songs = emotion_song_map.get('fear', [])  # safe fallback

    return random.sample(songs, min(n, len(songs)))

# -------------------------
# WEBCAM LOOP
# -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("🎥 Camera started")
print("Press 1 / 2 / 3 to play a song")
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face / 255.0
        face = face.reshape(1, 64, 64, 1)

        prediction = emotion_model.predict(face, verbose=0)
        max_prob = np.max(prediction)
        detected_emotion = emotion_labels[np.argmax(prediction)]

        # Add to buffer for stability if confident
        if max_prob >= CONFIDENCE_THRESHOLD:
            emotion_buffer.append(detected_emotion)

        # Update stable emotion based on buffer mode (majority voting)
        if len(emotion_buffer) >= 10:
            counts = Counter(emotion_buffer)
            mode_emotion, count = counts.most_common(1)[0]
            # Require at least 40% consistency in the buffer to change stable emotion
            if count >= (len(emotion_buffer) * 0.4):
                stable_emotion = mode_emotion

        current_time = time.time()

        # Refresh songs on emotion change OR after interval
        if stable_emotion:
            if (stable_emotion != current_emotion) or (current_time - last_refresh_time > REFRESH_INTERVAL):
                current_emotion = stable_emotion
                song_options = get_song_options(current_emotion, 4)
                last_refresh_time = current_time

        # Draw face + emotion
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"Emotion: {detected_emotion}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # -------------------------
    # DISPLAY SONG OPTIONS
    # -------------------------
    y_offset = 40
    cv2.putText(frame, "Press 1 / 2 / 3 to play:", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    for i, song in enumerate(song_options):
        text = f"{i+1}. {song['song']} - {song['artist']}"
        cv2.putText(frame, text, (10, y_offset + (i+1)*30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Emotion Based Song Recommendation", frame)

    # -------------------------
    # KEY HANDLING
    # -------------------------
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key in [ord('1'), ord('2'), ord('3')]:
        index = key - ord('1')
        if index < len(song_options):
            webbrowser.open(song_options[index]['youtube_link'])

cap.release()
cv2.destroyAllWindows()
