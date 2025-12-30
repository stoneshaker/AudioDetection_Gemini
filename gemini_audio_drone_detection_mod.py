import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import keras
import pickle
import joblib
import datetime

# --- 1. Configuration & Data Loading ---

# Define paths to your data folders
# You must create these folders and place your .wav files in them.
# For this example, we'll use placeholder paths.
start = datetime.datetime.now()
print(start)
DATA_DIR = "C:\\Users\\shane\\Data\\audio_data\\junk"
CATEGORIES = ["quadcopter", "not_quadcopter"]
saved_model_name = 'best_model_gemini_mod.keras'
callbacks = [
    keras.callbacks.ModelCheckpoint(
        saved_model_name, save_best_only=True, monitor="val_loss"
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=20, min_lr=0.0001
    ),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=50, verbose=1),
]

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
def make_model(input_shape):
    input_layer = keras.layers.Input(input_shape)

    conv1 = keras.layers.Conv1D(filters=64, kernel_size=3, padding="same")(input_layer)
    conv1 = keras.layers.BatchNormalization()(conv1)
    conv1 = keras.layers.ReLU()(conv1)

    conv2 = keras.layers.Conv1D(filters=16, kernel_size=3, padding="same")(conv1)
    conv2 = keras.layers.BatchNormalization()(conv2)
    conv2 = keras.layers.ReLU()(conv2)

    conv3 = keras.layers.Conv1D(filters=8, kernel_size=3, padding="same")(conv2)
    conv3 = keras.layers.BatchNormalization()(conv3)
    conv3 = keras.layers.ReLU()(conv3)
    
    conv4 = keras.layers.Conv1D(filters=4, kernel_size=3, padding="same")(conv3)
    conv4 = keras.layers.BatchNormalization()(conv4)
    conv4 = keras.layers.ReLU()(conv4)
    
    gap = keras.layers.GlobalAveragePooling1D()(conv4)
    
    flat = keras.layers.Flatten()(gap)


    output_layer = keras.layers.Dense(num_classes, activation="sigmoid")(flat)

    return keras.models.Model(inputs=input_layer, outputs=output_layer)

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
    scaler_filename = "my_scaler_mod.save"
    joblib.dump(scaler, scaler_filename)
    X_test_scaled = scaler.transform(X_test)
    num_classes = len(np.unique(y_train))
    print("\nTraining SVM model...")
    
    # Initialize the Support Vector Machine (SVM) Classifier
    # 'C=1.0' is the regularization parameter
    # 'kernel='rbf'' (Radial Basis Function) is a good default kernel
    # 'gamma='auto'' is the kernel coefficient
    model = SVC(kernel='rbf', C=1.0, gamma='auto', probability=True)
    model2 = make_model(input_shape=X_train_scaled.shape)#[1:])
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


    now = datetime.datetime.now()
    print(now)
    print("Time length =",now-start)

    # Open a file in binary write mode ('wb') and save the model
    with open('svc_model_mod.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    # --- 5. Predict on a New, Single Audio File ---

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
        
#6. Attempt with 
    model2.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    epochs = 500
    batch_size = 64
    history = model2.fit(
        X_train_scaled,
        y_train,
        batch_size=64,
        epochs=epochs,
        callbacks=callbacks,
        validation_split=0.2,
        verbose=1,
    )

    model2 = keras.models.load_model(saved_model_name)

    test_loss, test_acc = model2.evaluate(X_test_scaled, y_test)

    print("Test accuracy", test_acc)
    print("Test loss", test_loss)

    metric = "sparse_categorical_accuracy"
    plt.figure()
    plt.plot(history.history[metric])
    plt.plot(history.history["val_" + metric])
    plt.title("model " + metric)
    plt.ylabel(metric, fontsize="large")
    plt.xlabel("epoch", fontsize="large")
    plt.legend(["train", "val"], loc="best")
    plt.show()
    plt.close()

    from sklearn.metrics import confusion_matrix

#Predict
    y_prediction = model2.predict(x_test)

#Create confusion matrix and normalizes it over predicted (columns)
    print(y_prediction, y_test)
#print(np.shape(y_prediction), np.shape(y_test))
    result = confusion_matrix(y_test, np.rint(y_prediction[:,1]))
    print(result)
    