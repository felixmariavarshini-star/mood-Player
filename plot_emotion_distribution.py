import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Define the confusion matrix data from Analysis_and_Results.md
cm = np.array([
    [250, 10,  50,  30,  80,  20,  50],  # Angry
    [15,  50,  5,   5,   10,  5,   21],  # Disgust
    [40,  5,   230, 20,  80,  60,  61],  # Fear
    [20,  5,   20,  750, 40,  25,  39],  # Happy
    [70,  10,  70,  30,  270, 15,  128], # Sad
    [15,  2,   40,  25,  10,  300, 23],  # Surprise
    [40,  10,  50,  40,  110, 20,  337]  # Neutral
])

# Define the labels for the emotions
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Create a figure and axis
plt.figure(figsize=(10, 8))

# Plot the heatmap using seaborn
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels)

# Add titles and labels
plt.title('Emotion Detection Confusion Matrix', fontsize=16, pad=15)
plt.ylabel('Actual Emotion', fontsize=14)
plt.xlabel('Predicted Emotion', fontsize=14)

# Adjust layout
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()

# Save the plot as an image file
plt.savefig('confusion_matrix.png', dpi=300)
print("Confusion matrix saved as 'confusion_matrix.png'")

# Display the plot
plt.show()
