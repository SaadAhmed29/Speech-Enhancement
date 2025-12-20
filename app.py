# app.py
# ==========================================
# Streamlit Frontend for DTLN Audio Enhancement
# ==========================================

import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import tempfile
import os

from DTLN_model import DTLN_model


# ------------------------------------------
# Audio Processing Function (same as backend)
# ------------------------------------------
def process_file(model, audio_file_path, output_file_path):

    # load audio (force 16kHz + mono)
    in_data, fs = librosa.load(audio_file_path, sr=16000, mono=True)

    len_orig = len(in_data)

    # pad audio
    zero_pad = np.zeros(384)
    in_data = np.concatenate((zero_pad, in_data, zero_pad), axis=0)

    # model inference
    predicted = model.predict_on_batch(
        np.expand_dims(in_data, axis=0).astype(np.float32)
    )

    predicted_speech = np.squeeze(predicted)

    # remove padding
    predicted_speech = predicted_speech[384:384 + len_orig]

    # save enhanced file
    sf.write(output_file_path, predicted_speech, fs)


# ------------------------------------------
# Load Model (cached for performance)
# ------------------------------------------
@st.cache_resource
def load_dtl_model(weights_path):

    norm_stft = True if "_norm_" in weights_path else False

    modelClass = DTLN_model()
    modelClass.build_DTLN_model(norm_stft=norm_stft)
    modelClass.model.load_weights(weights_path)

    return modelClass.model


# ------------------------------------------
# Streamlit UI
# ------------------------------------------
st.set_page_config(page_title="DTLN Noise Suppression", layout="centered")

st.title("🔊 DTLN Audio Noise Suppression")
st.write("Upload a **noisy speech WAV file** and get an **enhanced version** using a Deep Learning model.")

# Model weights path
MODEL_WEIGHTS = "DTLN_model_finetune2.weights.h5"

# Load model
with st.spinner("Loading DTLN model..."):
    model = load_dtl_model(MODEL_WEIGHTS)

st.success("Model loaded successfully!")

# Upload audio
uploaded_file = st.file_uploader(
    "Upload Noisy Audio (.wav)",
    type=["wav"]
)

if uploaded_file is not None:

    st.audio(uploaded_file, format="audio/wav")
    st.write("🎧 **Original (Noisy) Audio**")

    if st.button("Enhance Audio 🚀"):

        with st.spinner("Enhancing audio..."):

            # Temporary files
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_in:
                tmp_in.write(uploaded_file.read())
                input_path = tmp_in.name

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_out:
                output_path = tmp_out.name

            # Process audio
            process_file(model, input_path, output_path)

            # Load enhanced audio
            enhanced_audio, fs = sf.read(output_path)

        st.success("Enhancement complete!")

        st.audio(enhanced_audio, sample_rate=fs)
        st.write("✨ **Enhanced Audio**")

        # Download button
        with open(output_path, "rb") as f:
            st.download_button(
                label="⬇️ Download Enhanced Audio",
                data=f,
                file_name="enhanced_audio.wav",
                mime="audio/wav"
            )

        # Clean up temp files
        os.remove(input_path)
        os.remove(output_path)

