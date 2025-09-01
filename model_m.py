import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import warnings

warnings.filterwarnings('ignore')

# Step 1: Emotion labels map for RAVDESS
emotion_dict = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Step 2: Extract MFCC features from audio
def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

# Step 3: Load data
data = []
labels = []
DATA_PATH = "P:\\CodeAlpha ML Internship\CodeAlpha_Emotion_Recognition\\audio_files"  # <-- change if different

for file in os.listdir(DATA_PATH):
    if file.endswith(".wav"):
        file_path = os.path.join(DATA_PATH, file)
        emotion_code = file.split("-")[2]
        emotion = emotion_dict.get(emotion_code)
        if emotion:
            features = extract_features(file_path)
            data.append(features)
            labels.append(emotion)

# Step 4: Convert to NumPy arrays
X = np.array(data)
y = np.array(labels)

# Step 5: Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Step 6: Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Step 7: Build model
model = Sequential([
    Dense(256, activation='relu', input_shape=(40,)),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(np.unique(y_encoded)), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 8: Train model
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Step 9: Evaluate
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
print("Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=le.classes_))

# Step 10: Save model
model.save("speech_emotion_model.h5")
model = tf.keras.models.load_model("speech_emotion_model.h5")

def predict_emotion(audio_path):
    feature = extract_features(audio_path).reshape(1, -1)
    prediction = model.predict(feature)
    return le.inverse_transform([np.argmax(prediction)])[0]
