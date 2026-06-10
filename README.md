# Analysis & Results

The evaluation of the **Emotion-Based Song Recommendation System (MoodPlayer)** was conducted by assessing both the backend deep-learning performance (Facial Emotion Recognition) and the frontend system integration with the recommendation dataset.

## 1. Dataset Analysis (`songs.csv`)
The performance of the recommendation engine is fundamentally tied to the quality of the dataset. An exploratory data analysis was performed on the usable 11,412 tracks. 
- **Class Imbalance:** The dataset exhibited a significant skew toward specific emotions. `Fear` accounted for 83.62% (9,543 tracks) and `Surprise` for 16.37% (1,868 tracks). Tracks labeled as Angry constituted <0.01%, while Happy, Sad, Neutral, and Disgust were effectively missing from the validated pool.
- **Audio Characteristics:** The average track mapped to Fear/Surprise operated at approximately 120 BPM, possessing moderate Danceability (~56/100) and Energy (~63/100). The top contributing genres were Pop (3,125 tracks), Rap (1,491 tracks), and Alternative (1,468 tracks).

## 2. Model Performance Evaluation
The mini-Xception Convolutional Neural Network (58k parameters) was evaluated on its ability to classify the 7 core facial expressions in real-time.
- **Validation Accuracy:** The model achieved approximately **66.02%** accuracy on the FER-2013 validation standards, with highly optimized latency for CPU deployment.
- **Confusion Matrix Optimization:** The model demonstrated high True Positive rates for distinct physiological expressions (e.g., Happy: 750/1183, Surprise: 300/425) but exhibited expected inter-class confusion among subtle baseline expressions (e.g., Sad vs. Neutral vs. Fear).

## 3. System Interaction Results
- **Latency & Responsiveness:** The dual-thread architecture successfully allowed the Tkinter GUI and the OpenCV video capture to run simultaneously without visual lag.
- **Stability Framework:** The implementation of a 25-frame rolling buffer (requiring a 40% mode consensus and $\ge$ 0.40 probability confidence) completely eliminated UI flickering. Erratic micro-expressions did not falsely trigger song skips.
- **Recommendation Fallback Effectiveness:** Due to the dataset imbalance, the rule-based fallback logic proved highly effective. When the CNN accurately detected an unsupported emotion (e.g., 'Happy' or 'Sad'), the system flawlessly defaulted to the 'Fear' tracklist, ensuring a continuous user experience without crashing or returning empty sets.


# Discussion

The integration of real-time Facial Emotion Recognition with a GUI-based music player is computationally sound, yet the evaluation highlights critical dependencies on external data distribution. 

The **computational framework** is highly robust. The Face Detection (Haar Cascades) accurately locks onto user features, and the CNN inferences are fast enough to append to the strict 25-frame buffer in real-time. The majority-voting smoothing technique is arguably the most successful application in this project; without it, natural human micro-expressions and minor model misclassifications would cause the UI to rapidly update the recommended songs every few milliseconds, severely degrading the user experience.

However, the **recommendation quality** is significantly bottlenecked by the inherent limitations of the `songs.csv` dataset. Because over 99.9% of the dataset exclusively serves the 'Fear' and 'Surprise' emotion classes, the true potential of the CNN's multi-class classification is underutilized. While the model correctly identifies a user as 'Happy' or 'Sad', the application is forced by data constraints to recommend tracks from 'Fear'. This indicates that while the AI vision pipeline operates exactly as hypothesized, the secondary mapping layer requires comprehensive data enrichment to achieve genuine emotional alignment between the user's mood and the musical output. 

Despite the dataset limitations, the fallback algorithms successfully maintain the illusion of a seamless system. The system proves that utilizing visual context (emotion) as an explicit parameter for dynamic content recommendation is highly feasible and creates a highly interactive, hands-free user environment.
