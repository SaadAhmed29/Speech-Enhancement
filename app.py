"""Streamlit front end for DTLN noise suppression."""

import io
from pathlib import Path

import streamlit as st

from enhancer import AudioError, enhance, load_audio, load_model, to_wav_bytes


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


st.set_page_config(page_title="DTLN Noise Suppression", layout="centered")

st.title("DTLN Audio Noise Suppression")
st.write("Upload a noisy speech WAV file and get an enhanced version.")

uploaded_file = st.file_uploader("Noisy audio (.wav)", type=["wav"])

if uploaded_file is None:
    st.session_state.pop("result", None)
    st.stop()

st.subheader("Original")
st.audio(uploaded_file.getvalue(), format="audio/wav")

if st.button("Enhance audio", type="primary"):
    st.session_state.pop("result", None)
    try:
        with st.spinner("Enhancing audio..."):
            samples = load_audio(io.BytesIO(uploaded_file.getvalue()))
            enhanced = enhance(get_model(), samples)
        # Kept in the session so the result survives reruns such as a download click.
        st.session_state["result"] = {
            "file_id": uploaded_file.file_id,
            "wav": to_wav_bytes(enhanced),
        }
    except (AudioError, FileNotFoundError) as error:
        st.error(str(error))

result = st.session_state.get("result")
if result and result["file_id"] == uploaded_file.file_id:
    st.subheader("Enhanced")
    st.audio(result["wav"], format="audio/wav")
    st.download_button(
        "Download enhanced audio",
        data=result["wav"],
        file_name=f"{Path(uploaded_file.name).stem}_enhanced.wav",
        mime="audio/wav",
    )
