import os
import pandas as pd
import numpy as np
import cv2

# Create main dataset folders
os.makedirs("dataset/train", exist_ok=True)
os.makedirs("dataset/test", exist_ok=True)

# Emotion labels (we will use 5 emotions)
emotion_map = {
    0: "angry",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

# Create emotion subfolders
for folder in ["train", "test"]:
    for emotion in emotion_map.values():
        os.makedirs(f"dataset/{folder}/{emotion}", exist_ok=True)

# Load CSV
data = pd.read_csv("fer2013.csv")

print("Processing images... Please wait...")

for index, row in data.iterrows():
    emotion = row["emotion"]
    
    # Skip emotions we are not using
    if emotion not in emotion_map:
        continue

    pixels = row["pixels"]
    usage = row["Usage"]

    # Convert pixel string to image
    image = np.array(pixels.split(), dtype="uint8")
    image = image.reshape((48, 48))

    # Decide folder
    if usage == "Training":
        folder = "train"
    else:
        folder = "test"

    # Save image
    emotion_name = emotion_map[emotion]
    filename = f"dataset/{folder}/{emotion_name}/{index}.jpg"
    cv2.imwrite(filename, image)

print("Dataset preparation complete!")
