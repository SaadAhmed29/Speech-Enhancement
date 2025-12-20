# -*- coding: utf-8 -*-

from DTLN_model import DTLN_model
import soundfile as sf
import librosa
import numpy as np

def process_file(model, audio_file_name, out_file_name):
    '''
    Read an audio file, process it by the DTLN network,
    and write the enhanced audio to a .wav file.
    '''

    # load audio (force 16kHz + mono)
    in_data, fs = librosa.core.load(audio_file_name, sr=16000, mono=True)

    # original length
    len_orig = len(in_data)

    # pad audio
    zero_pad = np.zeros(384)
    in_data = np.concatenate((zero_pad, in_data, zero_pad), axis=0)

    # model inference
    predicted = model.predict_on_batch(
        np.expand_dims(in_data, axis=0).astype(np.float32)
    )

    # remove batch dimension
    predicted_speech = np.squeeze(predicted)

    # remove padding
    predicted_speech = predicted_speech[384:384 + len_orig]

    # write enhanced file
    sf.write(out_file_name, predicted_speech, fs)


# ==================================================
# COLAB CONFIGURATION (EDIT THESE PATHS)
# ==================================================

INPUT_WAV = "/content/audio1.wav"        # path to noisy file
OUTPUT_WAV = "/content/enhanced1.wav"    # path to save enhanced file
MODEL_WEIGHTS = "C:\\Users\\Natasha\\Downloads\\Noise-Suppression\\finetuned_model\\DTLN_model_finetune.weights.h5"     # DTLN .h5 weights

# ==================================================
# LOAD MODEL
# ==================================================

# detect normalization flag
norm_stft = True if "_norm_" in MODEL_WEIGHTS else False

# create model instance
modelClass = DTLN_model()

# build NON-stateful model (offline processing)
modelClass.build_DTLN_model(norm_stft=norm_stft)

# load trained weights
modelClass.model.load_weights(MODEL_WEIGHTS)

# ==================================================
# PROCESS SINGLE FILE
# ==================================================

process_file(modelClass.model, INPUT_WAV, OUTPUT_WAV)

print("✅ Processing complete!")
print("Enhanced file saved at:", OUTPUT_WAV)
