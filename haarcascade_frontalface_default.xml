import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
import pandas as pd
import webbrowser
import time
import random
import sys
import os
from collections import deque, Counter
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# -------------------------
# LOAD DATASET & MODELS
# -------------------------
try:
    songs_df = pd.read_csv(resource_path("songs.csv"))
    songs_df = songs_df.dropna().drop_duplicates()
    songs_df['emotion'] = songs_df['emotion'].str.lower()
    valid_emotions = ['happy', 'sad', 'angry', 'neutral', 'surprise', 'fear', 'disgust']
    songs_df = songs_df[songs_df['emotion'].isin(valid_emotions)]
    songs_df['song'] = songs_df['song'].str.strip()
    songs_df['artist'] = songs_df['artist'].str.strip()

    emotion_song_map = {}
    for emotion in valid_emotions:
        emotion_song_map[emotion] = songs_df[songs_df['emotion'] == emotion].to_dict('records')

    face_cascade = cv2.CascadeClassifier(resource_path("haarcascade_frontalface_default.xml"))
    emotion_model = load_model(resource_path("emotion_model.h5"), compile=False)
except Exception as e:
    print(f"Error loading assets: {e}")
    exit()

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# -------------------------
# GUI CLASS
# -------------------------
class EmotionMusicGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("MoodPlayer - Emotion Based Music Recommender")
        self.root.geometry("1000x600")
        self.root.configure(bg="#121212")

        # State Variables
        self.emotion_buffer = deque(maxlen=25)
        self.CONFIDENCE_THRESHOLD = 0.40  # Minimum probability to accept prediction
        self.stable_emotion = None
        self.current_emotion = None
        self.song_options = []
        self.last_refresh_time = 0
        self.REFRESH_INTERVAL = 15
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.running = True

        self.setup_ui()
        self.update_frame()

    def setup_ui(self):
        # Style Configuration
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background="#121212")
        style.configure("TLabel", background="#121212", foreground="white", font=("Helvetica", 12))
        style.configure("Header.TLabel", font=("Helvetica", 24, "bold"), foreground="#1DB954")
        style.configure("Emotion.TLabel", font=("Helvetica", 18, "bold"), foreground="#FFD700")
        style.configure("Song.TButton", font=("Helvetica", 10), padding=10)

        # Main Layout
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Header
        self.header = ttk.Label(self.main_frame, text="MoodPlayer", style="Header.TLabel")
        self.header.grid(row=0, column=0, columnspan=2, pady=(0, 20), sticky="w")

        # Left Panel (Camera)
        self.cam_frame = ttk.Frame(self.main_frame)
        self.cam_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 20))

        # Pack emotion display FIRST at the bottom so it never gets pushed off screen
        self.emotion_display = ttk.Label(self.cam_frame, text="Detecting Emotion...", style="Emotion.TLabel")
        self.emotion_display.pack(side=tk.BOTTOM, pady=10)

        self.video_label = tk.Label(self.cam_frame, bg="black")
        self.video_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Right Panel (Recommendations) Fixed Width to 320px
        self.rec_frame = ttk.Frame(self.main_frame, width=320, height=520)
        self.rec_frame.grid(row=1, column=1, sticky="n", padx=(20, 0)) # sticky="n" prevents vertical stretching
        self.rec_frame.pack_propagate(False) # Prevent dynamic resizing from children
        self.rec_frame.grid_propagate(False)

        self.rec_title = ttk.Label(self.rec_frame, text="Suggested for you:", font=("Helvetica", 16, "bold"))
        self.rec_title.pack(anchor="w", pady=(0, 5))

        self.song_buttons_frame = ttk.Frame(self.rec_frame)
        self.song_buttons_frame.pack(fill=tk.BOTH, expand=False) # expand=False stops it from pushing metadata down

        self.song_buttons = []
        for i in range(4):
            btn = tk.Button(self.song_buttons_frame, text="", bg="#282828", fg="white", 
                            font=("Helvetica", 11), relief=tk.FLAT, activebackground="#3E3E3E", 
                            activeforeground="white", cursor="hand2", anchor="center", justify="center", 
                            padx=10, pady=5, wraplength=250, height=2)  # Fixed height in lines & text wrapping
            btn.pack(fill=tk.X, pady=3)
            self.song_buttons.append(btn)

        # Song Details Area
        self.details_frame = ttk.Frame(self.rec_frame, padding=10) # Reduced padding
        self.details_frame.pack(fill=tk.X, pady=(5, 0))  # Closer vertical spacing
        self.details_frame.configure(style="Details.TFrame")
        
        style.configure("Details.TFrame", background="#1E1E1E")
        style.configure("DetailKey.TLabel", foreground="#B3B3B3", font=("Helvetica", 10), background="#1E1E1E")
        style.configure("DetailVal.TLabel", foreground="#1DB954", font=("Helvetica", 11, "bold"), background="#1E1E1E")

        self.detail_labels = {}
        for idx, key in enumerate(["Genre", "Released", "Energy", "Tempo", "Popularity"]):
            row = idx // 2
            col = idx % 2
            lbl_key = ttk.Label(self.details_frame, text=f"{key}:", style="DetailKey.TLabel")
            lbl_key.grid(row=row*2, column=col, sticky="w", padx=5)
            
            # Use wraplength to prevent multi-word genres from pushing grid columns
            lbl_val = ttk.Label(self.details_frame, text="-", style="DetailVal.TLabel", wraplength=120)
            lbl_val.grid(row=row*2 + 1, column=col, sticky="w", padx=5, pady=(0, 2))
            self.detail_labels[key] = lbl_val

        self.details_frame.pack_forget() # Hide initially

        # Grid weights: Camera expands (weight=1), Rec Panel fixed (weight=0)
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.columnconfigure(1, weight=0, minsize=320)
        self.main_frame.rowconfigure(1, weight=1)

    def get_song_options(self, emotion, n=4):
        songs = emotion_song_map.get(emotion, [])
        
        # For angry, also include fear and disgust
        if emotion == 'angry':
            songs += emotion_song_map.get('fear', [])
            songs += emotion_song_map.get('disgust', [])
            
        if not songs:
            songs = emotion_song_map.get('fear', [])
        return random.sample(songs, min(n, len(songs)))

    def update_song_details(self, song):
        self.details_frame.pack(fill=tk.X, pady=(5, 0)) # Show the panel with closer alignment
        
        self.detail_labels["Genre"].config(text=str(song.get('genre', '-')).capitalize())
        self.detail_labels["Released"].config(text=str(song.get('release date', '-')))
        self.detail_labels["Energy"].config(text=f"{float(song.get('energy', 0)):.0f}%")
        self.detail_labels["Tempo"].config(text=f"{float(song.get('tempo', 0)):.0f} BPM")
        self.detail_labels["Popularity"].config(text=f"{song.get('popularity', '-')}/100")

    def play_song(self, song):
        webbrowser.open(song['youtube_link'])

    def update_recommendations(self):
        self.song_options = self.get_song_options(self.current_emotion, 4)
        for i, song in enumerate(self.song_options):
            # Truncate overly long text strings to prevent horizontal UI stretching
            song_name = song['song'] if len(song['song']) <= 32 else song['song'][:29] + '...'
            artist_name = song['artist'] if len(song['artist']) <= 35 else song['artist'][:32] + '...'
            text = f"{song_name}\n{artist_name}"
            
            btn = self.song_buttons[i]
            btn.config(text=text, command=lambda s=song: self.play_song(s))
            btn.pack(fill=tk.X, pady=3)
            
            # Hover bindings
            btn.bind("<Enter>", lambda e, s=song: self.update_song_details(s))
        
        # Hide extra buttons if less than 4
        for j in range(len(self.song_options), 4):
            self.song_buttons[j].pack_forget()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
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
                
                # Only add to buffer if prediction is confident
                if max_prob >= self.CONFIDENCE_THRESHOLD:
                    self.emotion_buffer.append(detected_emotion)
                
                # Update stable emotion based on buffer mode (majority voting)
                if len(self.emotion_buffer) >= 10:
                    counts = Counter(self.emotion_buffer)
                    mode_emotion, count = counts.most_common(1)[0]
                    # Require at least 40% consistency in the buffer to change stable emotion
                    if count >= (len(self.emotion_buffer) * 0.4):
                        self.stable_emotion = mode_emotion

                cv2.rectangle(frame, (x, y), (x+w, y+h), (29, 185, 84), 2)
                cv2.putText(frame, detected_emotion.capitalize(), (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (29, 185, 84), 2)

            current_time = time.time()
            if self.stable_emotion:
                self.emotion_display.config(text=f"Feeling: {self.stable_emotion.capitalize()}")
                if (self.stable_emotion != self.current_emotion) or (current_time - self.last_refresh_time > self.REFRESH_INTERVAL):
                    self.current_emotion = self.stable_emotion
                    self.update_recommendations()
                    self.last_refresh_time = current_time

            # Convert to PhotoImage
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        if self.running:
            self.root.after(10, self.update_frame)

    def on_closing(self):
        self.running = False
        self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionMusicGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
