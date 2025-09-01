# 🎙️ Emotion Recognition from Speech

This project uses machine learning to recognize human emotions from speech audio using MFCC features and a deep learning model built with TensorFlow.

---

## 📁 Project Structure

CodeAlpha_Emotion_Recognition/
│
├── audio/ # Folder containing 1600+ WAV files
├── model/ # Trained model and label encoder will be saved here
│ ├── speech_emotion_model.h5
│ └── label_encoder.pkl
│
├── data_preparation.py # Extracts MFCC features and labels from audio files
├── train_model.py # Trains the deep learning model
├── predict_emotion.py # Predicts emotion from a single audio file or all in folder
└── emotion_predictions.csv # Output predictions (if batch mode is used)

yaml
Copy
Edit

---

## 🧠 Model Overview

- **Features**: 40 MFCCs extracted from each WAV file
- **Architecture**:
  - Dense(256, ReLU) + Dropout(0.3)
  - Dense(128, ReLU) + Dropout(0.3)
  - Dense(64, ReLU)
  - Output Layer with Softmax
- **Loss Function**: Sparse Categorical Crossentropy
- **Optimizer**: Adam
- **Epochs**: 100

---

## 🚀 How to Run

### 1. 🧹 Data Preparation
Put your `.wav` files in the `audio/` folder.

### 2. 🏋️ Train the Model

```bash
python train_model.py
Trains the model and saves it to model/speech_emotion_model.h5

Saves label encoder to model/label_encoder.pkl

3. 🎯 Predict Emotion from a File
Edit predict_emotion.py and specify the path to your .wav file:

python
Copy
Edit
result = predict_emotion("audio/03-01-01-01-01-01-01.wav")
print("Predicted Emotion:", result)
Then run:

bash
Copy
Edit
python predict_emotion.py
4. 📋 Batch Prediction (Optional)
The script also supports predicting all .wav files in the audio/ directory and saves results to emotion_predictions.csv.

📦 Requirements
Install dependencies:

bash
Copy
Edit
pip install -r requirements.txt
requirements.txt:
nginx
Copy
Edit
numpy
librosa
tensorflow
scikit-learn
💡 Purpose
This project demonstrates how deep learning can classify human emotions from speech. It's useful in:

Human-computer interaction

Call center analysis

Mental health monitoring

Virtual assistants

📄 License
MIT License — feel free to use and modify this project.

👨‍💻 Author
Harshvardhan Sutar
📧 harshvardhansutar@gmail.com
🎓 Built during the CodeAlpha ML Internship

yaml
Copy
Edit

---

Would you like me to generate the `requirements.txt` or batch prediction CSV export too?








Ask ChatGPT
