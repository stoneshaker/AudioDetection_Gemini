import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import keras
import datetime
import pickle
import joblib

scaler = joblib.load("my_scaler_mod.save")



# Open the file in binary read mode ('rb') and load the model
with open('svc_model.pkl', 'rb') as f:
    model = pickle.load(f)
# --- 1. Configuration & Data Loading ---

# Define paths to your data folders
# You must create these folders and place your .wav files in them.
# For this example, we'll use placeholder paths.
start = datetime.datetime.now()
print(start)
DATA_DIR = "C:\\Users\\shane\\Data\\audio_data"
CATEGORIES = ["quadcopter", "not_quadcopter"]

# Function to extract features (MFCCs) from an audio file
def extract_features(file_path):
    """
    Extracts MFCCs from an audio file.
    
    MFCCs (Mel-Frequency Cepstral Coefficients) are a standard feature
    representation for audio signals.
    """
    try:
        # Load the audio file
        # y is the audio time series, sr is the sampling rate
        y, sr = librosa.load(file_path, res_type='kaiser_fast', duration=5) 
        # print('Sample rate =',sr)
        
        # Extract MFCCs
        # n_mfcc is the number of coefficients to return
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=60, fmax=2000)
        
        # To get a single feature vector per file, we average the coefficients
        # across the time (axis=1)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        
        return mfccs_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

print("\nTesting prediction on a new file...")

# ---
# NOTE: Replace 'path/to/your/new_file.wav' with a real audio file
# for this part to work.
# ---

# EXAMPLE_FILE = "path/to/your/new_file.wav" 
# EXAMPLE_FILE = os.path.join(DATA_DIR, "386702__tommy_mooney__drone-flying.wav") # Mock path
EXAMPLE_FILE = os.path.join(DATA_DIR, "output_noisy.wav") # Mock path

if os.path.exists(EXAMPLE_FILE):
# 1. Extract features from the new file
    new_features = extract_features(EXAMPLE_FILE)

    if new_features is not None:
        # 2. Reshape and scale the features just like the training data
        new_features_scaled = scaler.transform(new_features.reshape(1, -1))
            
        # 3. Make a prediction
        prediction = model.predict(new_features_scaled)
        prediction_proba = model.predict_proba(new_features_scaled)
            
        # 4. Interpret the result
        predicted_category = CATEGORIES[prediction[0]]
        confidence = prediction_proba[0][prediction[0]]
            
        print(f"The file '{EXAMPLE_FILE}' is classified as: **{predicted_category}**")
        print(f"Confidence: {confidence * 100:.2f}%")
    else:
        print(f"Could not process the example file: {EXAMPLE_FILE}")
else:
    print(f"Example file not found: {EXAMPLE_FILE}")
    print("Skipping single file prediction test.")
        