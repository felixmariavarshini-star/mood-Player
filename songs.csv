import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("songs.csv")

# Preprocess to match main.py logic exactly
df = df.dropna()
df = df.drop_duplicates()
df['emotion'] = df['emotion'].str.lower()
valid_emotions = ['happy', 'sad', 'angry', 'neutral', 'surprise', 'fear', 'disgust']
df = df[df['emotion'].isin(valid_emotions)]

# Count emotions and ensure exactly 5 specified emotions are shown
emotion_counts = df['emotion'].value_counts()
target_emotions = ['fear', 'surprise', 'angry', 'happy', 'sad']
emotion_counts = emotion_counts.reindex(target_emotions, fill_value=0)

# Plot bar chart
plt.figure(figsize=(10, 6))
# Create a bar plot using pandas plotting
ax = emotion_counts.plot(kind='bar', color='skyblue', edgecolor='black')

# Labels
plt.title("Emotion Distribution in Dataset (Cleaned)", fontsize=16)
plt.xlabel("Emotion", fontsize=14)
plt.ylabel("Number of Songs", fontsize=14)

# Add exact value counts on top of bars
for bar in ax.patches:
    ax.annotate(format(bar.get_height(), '.0f'), 
                   (bar.get_x() + bar.get_width() / 2, 
                    bar.get_height()), ha='center', va='center',
                   size=12, xytext=(0, 8),
                   textcoords='offset points')

plt.xticks(rotation=45)
plt.tight_layout()

# Save the plot as an image
plt.savefig('emotion_distribution.png', dpi=300)
print("Bar chart saved as 'emotion_distribution.png'")

# Show plot
plt.show()
