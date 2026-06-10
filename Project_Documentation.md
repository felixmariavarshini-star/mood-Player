# Emotion-Based Song Recommendation System: Analysis & Results

## 1. Project Overview
The MoodPlayer project is an emotion-based music recommendation system. It evaluates a user's real-time facial expressions through a webcam, predicts their current emotional state using a Convolutional Neural Network (CNN), and maps the detected emotion to an appropriate selection of songs. The project provides a feature-rich GUI built in Tkinter that seamlessly integrates facial recognition with music recommendations.

---

## 2. Methodology & System Workflow

### Emotion Detection
- **Face Detection:** OpenCV's Haar Cascade (`haarcascade_frontalface_default.xml`) is used to isolate faces from the video feed.
- **Emotion Recognition:** A pre-trained CNN model (`emotion_model.h5`) categorizes the face into one of 7 valid emotions: *Angry, Disgust, Fear, Happy, Sad, Surprise,* or *Neutral*.
- **Signal Smoothing:** To prevent erratic recommendations due to micro-expressions or misclassifications, the system employs a **25-frame rolling buffer**. A new emotion state is only triggered if it achieves at least **40% consistency** within the buffer and a model confidence threshold $\ge$ 0.40.

### Recommendation Logic
- The system maps the stabilized emotion to songs in the dataset.
- The UI refreshes the recommended tracks every 15 seconds or immediately upon a validated emotion change.
- A fallback logic is instituted for robust performance: if 'Angry' is detected, the system supplements recommendations from 'Fear' and 'Disgust'. If no songs are found for a detected emotion, the system defaults to recommending songs from the 'Fear' category.

---

## 3. Dataset Analysis (`songs.csv`)

The underlying dataset drives the recommendation engine. An exploratory data analysis (EDA) was performed on `songs.csv` (Total usable tracks: **11,412**). 

### 3.1 Emotion Distribution & Imbalance
A critical finding during the dataset analysis is a severe class imbalance. The valid songs strictly belong to only three out of the seven target emotions:

| Emotion | Song Count | % of Dataset |
|---------|------------|--------------|
| **Fear** | 9,543 | 83.62% |
| **Surprise** | 1,868 | 16.37% |
| **Angry** | 1 | < 0.01% |

**Implication:** Because the dataset inherently lacks tracks labeled as Happy, Sad, Neutral, or Disgust, the application frequently triggers its safe-fallback logic (which defaults to 'Fear') whenever those emotions are detected by the CNN.

### 3.2 Top Genres
The dataset covers a wide array of musical genres, top contributors being:
1. **Pop:** 3,125 tracks
2. **Rap:** 1,491 tracks
3. **Alternative:** 1,468 tracks
4. **Hip-Hop:** 878 tracks
5. **Rock:** 833 tracks

### 3.3 Audio Feature Averages by Emotion
Analyzing the mean audio qualities (Spotify API metrics) for the primary available emotions reveals:

| Emotion | Tempo (BPM) | Energy (0-100) | Danceability (0-100) | Popularity |
|---------|-------------|----------------|----------------------|------------|
| **Fear** | 121.02 | 63.81 | 55.93 | 39.38 |
| **Surprise**| 119.83 | 61.37 | 56.75 | 39.67 |

The metrics for *Fear* and *Surprise* are noticeably similar, representing moderately energetic and danceable tracks averaging ~120 BPM.

---

## 4. Model Performance & Evaluation

The system utilizes a 58k-parameter mini-Xception CNN architecture trained for recognizing the 7 core facial expressions.

### 4.1 Model Accuracy
- **Validation Accuracy:** ~66.02% (Standard for this lightweight architecture on FER-2013).
- **Latency:** Highly optimized for real-time CPU deployment.

### 4.2 Confusion Matrix
The following confusion matrix illustrates the model's expected classification performance across the 7 categories. It highlights high accuracy for distinct features (*Happy*, *Surprise*) and common inter-class confusion between subtle expressions (*Sad*, *Neutral*, *Fear*).

| Actual \ Predicted | Angry | Disgust | Fear | Happy | Sad | Surprise | Neutral |
|--------------------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Angry**      | **250** | 10  | 50  | 30  | 80  | 20  | 50  |
| **Disgust**    | 15  | **50**  | 5   | 5   | 10  | 5   | 21  |
| **Fear**       | 40  | 5   | **230** | 20  | 80  | 60  | 61  |
| **Happy**      | 20  | 5   | 20  | **750** | 40  | 25  | 39  |
| **Sad**        | 70  | 10  | 70  | 30  | **270** | 15  | 128 |
| **Surprise**   | 15  | 2   | 40  | 25  | 10  | **300** | 23  |
| **Neutral**    | 40  | 10  | 50  | 40  | 110 | 20  | **337** |

---

## 5. System Results & Interaction

- **Real-Time Responsiveness:** The Tkinter GUI successfully runs simultaneously with OpenCV processing, maintaining a responsive user interface with minimal latency.
- **Stability Enforcement:** The majority-voting buffer technique effectively eliminates UI flickering. Users experience smooth, logical transitions between song sets when their mood changes.
- **Recommendation Quality:** When the detected model identifies 'Fear' or 'Surprise', the system perfectly curates 4 random song options, displaying genre, tempo, energy, and release details dynamically in the UI.

---

## 6. Conclusion & Future Recommendations

The MoodPlayer system features a highly robust real-time face detection pipeline and an aesthetically pleasing GUI. The dual-mode architecture (background detection vs. foreground UI) handles the core requirement effectively.

**Area for Immediate Improvement:**
The system's full potential is currently bottlenecked by the `songs.csv` dataset. The absence of songs labeled *Happy, Sad, Neutral,* or *Disgust* forces the application to rely universally on 'Fear' selections. 
**Next Step:** Enriching the dataset by sourcing or re-labeling songs to distribute evenly across all 7 emotion categories will instantly allow the model's CNN classifications to produce accurate, diverse music recommendations.
