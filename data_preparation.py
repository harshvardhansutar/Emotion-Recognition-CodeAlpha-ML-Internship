import os
import librosa
import numpy as np

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, sr=None, duration=3, offset=0.5)
        if audio.size == 0:
            raise ValueError("Loaded audio is empty")
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        if mfccs.size == 0:
            raise ValueError("MFCC extraction returned empty array")
        mfccs_processed = np.mean(mfccs.T, axis=0)
        return mfccs_processed
    except Exception as e:
        print(f"Error parsing '{file_path}': {type(e).__name__}: {e}")
        return None

def prepare_dataset(directory):
    features = []
    labels = []

    for root, _, files in os.walk(directory):
        for file in files:
            if not file.lower().endswith(".wav"):
                continue
            file_path = os.path.join(root, file)

            # Example: RAVDESS naming convention has emotion code at index 2
            parts = file.split("-")
            if len(parts) < 3:
                print(f"Skipping unexpectedly named file: {file}")
                continue
            emotion_code = parts[2]
            labels.append(emotion_code)

            feature = extract_features(file_path)
            if feature is not None:
                features.append(feature)
            else:
                # remove corresponding label if feature failed
                labels.pop()

    if len(features) == 0:
        print("WARNING: No features extracted. Check that WAV files are valid and readable.")
    else:
        print(f"Extracted features from {len(features)} files. Label distribution:")
        from collections import Counter
        print(Counter(labels))

    return np.array(features), np.array(labels)
