import os
import librosa
import numpy as np
import tensorflow as tf
import pickle
import pandas as pd

# Load label encoder
with open("model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Load trained model
model = tf.keras.models.load_model("model/speech_emotion_model.h5")

# Feature extraction function
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Prediction function
def predict_emotion(file_path):
    features = extract_features(file_path)
    if features is None:
        return None
    features = np.expand_dims(features, axis=0)
    prediction = model.predict(features, verbose=0)
    emotion_index = np.argmax(prediction)
    emotion_label = le.inverse_transform([emotion_index])[0]
    return emotion_label

# Directory containing all .wav files
AUDIO_DIR = "audio"
results = []

# Loop through all audio files
for filename in os.listdir(AUDIO_DIR):
    if filename.endswith(".wav"):
        file_path = os.path.join(AUDIO_DIR, filename)
        emotion = predict_emotion(file_path)
        if emotion:
            results.append({"filename": filename, "predicted_emotion": emotion})

# Save to CSV
df = pd.DataFrame(results)
df.to_csv("emotion_predictions.csv", index=False)

print("Predictions saved to 'emotion_predictions.csv'")
