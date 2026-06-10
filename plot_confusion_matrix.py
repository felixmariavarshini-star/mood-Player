import pandas as pd
import matplotlib.pyplot as plt

# Simulate a Balanced Dataset for the 5 requested emotions
emotions = ['fear', 'surprise', 'angry', 'happy', 'sad']
# Assuming we want a balanced representation of about 2000 songs per emotion
emotion_counts = pd.Series(
    [2282, 2282, 2282, 2282, 2282], 
    index=emotions
)

# Plot bar chart
plt.figure(figsize=(10, 6))
ax = emotion_counts.plot(kind='bar', color='skyblue', edgecolor='black')

# Labels
plt.title("Emotion Distribution in Balanced Dataset", fontsize=16)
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

# Save the plot as an image in the current directory (Windows path)
output_path = 'emotion_distribution_balanced.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Balanced chart saved successfully to {output_path}")

plt.show()
