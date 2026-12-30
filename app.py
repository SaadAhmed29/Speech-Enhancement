"""Streamlit front end for DTLN noise suppression."""

import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from enhancer import (SAMPLE_RATE, AudioError, enhance, load_audio, load_model,
                      to_wav_bytes)

WAVEFORM_POINTS = 500
REPOSITORY_URL = "https://github.com/SaadAhmed29/Speech-Enhancement"


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds:02d} s"


def waveform_chart(samples, limit, color):
    """Draw the min/max envelope of a signal on a fixed amplitude scale."""
    step = max(1, int(np.ceil(len(samples) / WAVEFORM_POINTS)))
    starts = np.arange(0, len(samples), step)
    data = pd.DataFrame({
        "time": starts / SAMPLE_RATE,
        "low": np.minimum.reduceat(samples, starts),
        "high": np.maximum.reduceat(samples, starts),
    })
    return (
        alt.Chart(data, height=160)
        .mark_area(color=color, line=False)
        .encode(
            x=alt.X("time:Q", title="Time (s)", axis=alt.Axis(grid=False),
                    scale=alt.Scale(domain=[0, len(samples) / SAMPLE_RATE], nice=False)),
            y=alt.Y("low:Q", axis=None,
                    scale=alt.Scale(domain=[-limit, limit], nice=False)),
            y2="high:Q",
            tooltip=[
                alt.Tooltip("time:Q", title="Time (s)", format=".2f"),
                alt.Tooltip("low:Q", title="Lowest", format=".3f"),
                alt.Tooltip("high:Q", title="Highest", format=".3f"),
            ],
        )
    )


def show_banner():
    """Draw a decorative waveform that goes from noisy (gray) to clean (blue)."""
    rng = np.random.default_rng(3)
    count = 88
    bars = []
    for i in range(count):
        position = i / (count - 1)
        speech = abs(np.sin(i * 0.36)) ** 1.5 * 44
        noise = rng.uniform(8, 34) * max(0.0, 1 - position * 1.9)
        height = max(3.0, min(60.0, speech + noise))
        color = "#8a8a8a" if position < 0.5 else "#338ced"
        bars.append(f'<rect x="{i * 8}" y="{32 - height / 2:.1f}" width="4" '
                    f'height="{height:.1f}" rx="2" fill="{color}"/>')
    width = count * 8 - 4
    st.image(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="64" '
             f'viewBox="0 0 {width} 64">{"".join(bars)}</svg>', width="stretch")


def show_about():
    st.subheader("About the project", anchor=False)
    st.write(
        "This app cleans up speech with a Dual-signal Transformation LSTM Network (DTLN), "
        "a compact model of about one million parameters. It was fine-tuned from "
        "pretrained weights on pairs of noisy and clean recordings."
    )
    steps = [
        (":material/equalizer:", "Filter the spectrum",
         "The first stage finds the frequencies that belong to speech and turns down the rest."),
        (":material/tune:", "Refine the signal",
         "The second stage works on learned features to remove noise that is left over."),
        (":material/graphic_eq:", "Rebuild the audio",
         "The cleaned frames are joined into a recording of the same length."),
    ]
    for column, (icon, title, text) in zip(st.columns(3, gap="medium"), steps):
        column.markdown(f"{icon} **{title}**")
        column.caption(text)
    st.caption(f"[Source code]({REPOSITORY_URL}) · "
               "Based on [DTLN](https://github.com/breizhn/DTLN) by Nils L. Westhausen")


def show_audio(title, samples, wav, limit, color):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.altair_chart(waveform_chart(samples, limit, color), width="stretch")
        st.audio(wav, format="audio/wav")


st.set_page_config(page_title="DTLN Noise Suppression", page_icon=":material/graphic_eq:",
                   layout="centered")

show_banner()
st.title("Noise suppression", anchor=False)
st.write("Remove background noise from a speech recording. "
         "Upload a WAV file, then compare the two versions and download the result.")

uploaded_file = st.file_uploader("Noisy recording", type=["wav"])

if uploaded_file is None:
    st.session_state.pop("result", None)
    st.divider()
    show_about()
    st.stop()

wav = uploaded_file.getvalue()
try:
    samples = load_audio(io.BytesIO(wav))
except AudioError as error:
    st.error(f"{error} Try another WAV file.", icon=":material/error:")
    st.stop()

# Kept in the session so the result survives reruns such as a download click.
result = st.session_state.get("result")
if result and result["file_id"] != uploaded_file.file_id:
    result = None

if result is None:
    # The slot is emptied once the result is ready.
    action = st.empty()
    if action.button("Enhance audio", type="primary", icon=":material/auto_fix_high:"):
        try:
            with action, st.spinner("Enhancing audio. Long recordings can take a while."):
                enhanced = enhance(get_model(), samples)
        except FileNotFoundError as error:
            st.error(str(error), icon=":material/error:")
            st.stop()
        action.empty()
        result = {
            "file_id": uploaded_file.file_id,
            "samples": enhanced,
            "wav": to_wav_bytes(enhanced),
        }
        st.session_state["result"] = result

if result:
    st.download_button(
        "Download enhanced audio",
        data=result["wav"],
        file_name=f"{Path(uploaded_file.name).stem}_enhanced.wav",
        mime="audio/wav",
        type="primary",
        icon=":material/download:",
    )

# Both waveforms share one scale so that their levels can be compared.
limit = float(np.abs(samples).max())
if result:
    limit = max(limit, float(np.abs(result["samples"]).max()))
limit = limit or 1.0

if result:
    show_audio("Enhanced", result["samples"], result["wav"], limit, "#338ced")
show_audio("Original", samples, wav, limit, "#8a8a8a")

st.caption(f"{uploaded_file.name}, {format_duration(len(samples) / SAMPLE_RATE)}. "
           "Audio is processed and saved as 16 kHz mono.")
