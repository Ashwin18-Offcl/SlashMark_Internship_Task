# Step 1: Import Libraries
import numpy as np
import librosa
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras import layers, models

# Step 2: Feature Extraction
def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db

# Step 3: Dataset Preparation
X = []
y = []

genres = 'blues classical country disco hiphop jazz metal pop reggae rock'.split()

for i, genre in enumerate(genres):
    folder = f"dataset/{genre}"
    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        data = extract_features(file_path)
        if data.shape == (128, 129):  # Ensure consistency
            X.append(data)
            y.append(i)

X = np.array(X)
y = tf.keras.utils.to_categorical(y)

# Reshape for CNN
X = X[..., np.newaxis]

# Step 4: Build Model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=X.shape[1:]),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

# Step 5: Compile
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Step 6: Train
history = model.fit(X, y, epochs=20, batch_size=32, validation_split=0.2)

# Step 7: Save Model
model.save("music_genre_model.h5")