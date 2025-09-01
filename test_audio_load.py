import librosa
import os

file_path = r"P:\CodeAlpha ML Internship\CodeAlpha_Emotion_Recognition\audio\03-01-08-02-02-02-11.wav"

print("Exists:", os.path.exists(file_path))
try:
    y, sr = librosa.load(file_path, sr=None)
    print("Loaded audio shape:", y.shape, "Sample rate:", sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    print("MFCC shape:", mfcc.shape)
except Exception as e:
    print("Error during manual load:", type(e).__name__, e)
