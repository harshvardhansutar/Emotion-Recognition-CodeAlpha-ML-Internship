import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
import pickle

from data_preparation import prepare_dataset
import os
os.makedirs("model", exist_ok=True)

# Load dataset
X, y = prepare_dataset(r"P:\CodeAlpha ML Internship\CodeAlpha_Emotion_Recognition\audio")

print("Raw X shape:", X.shape)
print("Raw y shape:", y.shape)
if X.size == 0 or y.size == 0:
    raise RuntimeError("No data loaded; aborting training.")

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save the label encoder
with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', input_shape=(40,)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(np.unique(y_encoded)), activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test))

# Save model
model.save("model/speech_emotion_model.h5")
