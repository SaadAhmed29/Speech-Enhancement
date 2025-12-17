# ==========================================
# DTLN FOLDER ENHANCEMENT SCRIPT (COLAB)
# ==========================================

import os
import numpy as np
import soundfile as sf
import librosa
from DTLN_model import DTLN_model

# PATH CONFIG (EDIT THESE)
NOISY_FOLDER = "/content/voicebank_demand/test/noisy"
ENHANCED_FOLDER = "/content/enhanced"
MODEL_WEIGHTS = "/content/models_DTLN_model_finetune/DTLN_model_finetune.weights.h5"

FS = 16000

# CREATE OUTPUT FOLDER
os.makedirs(ENHANCED_FOLDER, exist_ok=True)

# DETERMINE MODEL TYPE
if "_norm_" in MODEL_WEIGHTS:
    norm_stft = True
else:
    norm_stft = False

# LOAD MODEL
modelClass = DTLN_model()
modelClass.build_DTLN_model(norm_stft=norm_stft)
modelClass.model.load_weights(MODEL_WEIGHTS)

print("✅ Model loaded successfully")

# PROCESS EACH FILE
for file in sorted(os.listdir(NOISY_FOLDER)):
    if not file.endswith(".wav"):
        continue

    in_path = os.path.join(NOISY_FOLDER, file)
    out_path = os.path.join(ENHANCED_FOLDER, file)

    # Load audio (force mono + 16kHz)
    noisy, fs = librosa.load(in_path, sr=FS, mono=True)

    # Save original length
    orig_len = len(noisy)

    # Pad (DTLN requirement)
    pad = np.zeros(384)
    noisy = np.concatenate([pad, noisy, pad])

    # Model inference
    enhanced = modelClass.model.predict_on_batch(
        np.expand_dims(noisy, axis=0).astype(np.float32)
    )

    # Remove padding
    enhanced = np.squeeze(enhanced)
    enhanced = enhanced[384:384 + orig_len]

    # Save enhanced file
    sf.write(out_path, enhanced, FS)

    print(f"✔ Enhanced: {file}")

print("\n🎉 All files processed successfully!")