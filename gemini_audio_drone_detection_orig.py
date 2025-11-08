import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Configuration & Data Loading ---

# Define paths to your data folders
# You must create these folders and place your .wav files in them.
# For this example, we'll use placeholder paths.
DATA_DIR = "audio_data"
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
        
        # Extract MFCCs
        # n_mfcc is the number of coefficients to return
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        
        # To get a single feature vector per file, we average the coefficients
        # across the time (axis=1)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        
        return mfccs_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Function to load audio files and extract features
def load_data(data_dir):
    """
    Loads all audio files from subdirectories (categories)
    and extracts features for each one.
    """
    features = []
    labels = []

    print("Starting feature extraction...")
    
    # Check if the main data directory exists
    if not os.path.exists(data_dir):
        print(f"Error: Data directory '{data_dir}' not found.")
        print("Please create it and add 'quadcopter' and 'not_quadcopter' subfolders with .wav files.")
        return None, None

    for category in CATEGORIES:
        category_path = os.path.join(data_dir, category)
        
        if not os.path.exists(category_path):
            print(f"Warning: Category folder '{category_path}' not found. Skipping.")
            continue
            
        label = CATEGORIES.index(category)  # 0 for quadcopter, 1 for not_quadcopter
        
        for filename in os.listdir(category_path):
            if filename.endswith(".wav"): # Process only .wav files
                file_path = os.path.join(category_path, filename)
                
                # Extract features
                data = extract_features(file_path)
                
                if data is not None:
                    features.append(data)
                    labels.append(label)

    print(f"Feature extraction complete. Loaded {len(features)} files.")
    
    if not features:
        print("Error: No features were loaded. Ensure your audio files are in the correct folders.")
        return None, None
        
    return np.array(features), np.array(labels)


# --- 2. Load and Prepare Data ---

# Load features and labels
X, y = load_data(DATA_DIR)

if X is None or y is None:
    print("Exiting due to data loading error.")
else:
    print(f"Total features shape: {X.shape}")
    print(f"Total labels shape: {y.shape}")

    # --- 3. Split, Scale, and Train Model ---

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale the features
    # This standardizes the data (mean=0, variance=1) which is important for SVMs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining SVM model...")
    
    # Initialize the Support Vector Machine (SVM) Classifier
    # 'C=1.0' is the regularization parameter
    # 'kernel='rbf'' (Radial Basis Function) is a good default kernel
    # 'gamma='auto'' is the kernel coefficient
    model = SVC(kernel='rbf', C=1.0, gamma='auto', probability=True)
    print('Shape of X_train_scaled is ',np.shape(X_train_scaled))

    # Train the model
    model.fit(X_train_scaled, y_train)

    print("Model training complete.")

    # --- 4. Evaluate the Model ---

    print("\nEvaluating model...")
    
    # Make predictions on the test set
    y_pred = model.predict(X_test_scaled)

    # Calculate and print the accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    # Print a detailed classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES))


    # --- 5. Predict on a New, Single Audio File ---

    print("\nTesting prediction on a new file...")
    
    # ---
    # NOTE: Replace 'path/to/your/new_file.wav' with a real audio file
    # for this part to work.
    # ---
    
    EXAMPLE_FILE = "C:\\Users\\stone\\acoustic\\Data\\SPCUP19\\Ideas\\free_flight_1.wav" 
    #EXAMPLE_FILE = os.path.join(DATA_DIR, "quadcopter", "test_drone_sound.wav") # Mock path
    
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