"""
streamlit_app.py
Interactive web app for Speech Confidence Analysis.
Supports both baseline (handcrafted features) and hybrid (CNN + features) models.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import tempfile
import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

st.set_page_config(
    page_title="Speech Confidence Analyzer",
    page_icon="🎙️",
    layout="wide",
)


# ── Helpers ──────────────────────────────────────────────────────────────────

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def model_exists(hybrid: bool) -> bool:
    if hybrid:
        return os.path.exists(os.path.join(MODELS_DIR, "cnn_model.pt"))
    return os.path.exists(os.path.join(MODELS_DIR, "confidence_model.pkl"))


def plot_waveform_and_spectrogram(audio, sr):
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.5))

    librosa.display.waveshow(audio, sr=sr, ax=axes[0], color="#4F8BF9")
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(log_mel, sr=sr, hop_length=512,
                                    x_axis="time", y_axis="mel", ax=axes[1], cmap="magma")
    axes[1].set_title("Mel Spectrogram")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.tight_layout()
    return fig


def confidence_color(level):
    return {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(level, "⚪")


# ── UI ───────────────────────────────────────────────────────────────────────

st.title("🎙️ Speech Confidence Analyzer")
st.markdown(
    "Upload a **.wav** audio file or record via microphone to predict the speaker's **confidence level** "
    "along with pause, volume, stutter analysis, and Mel spectrogram visualization."
)

# Input method selection
input_method = st.radio(
    "Choose input method:",
    ["Upload WAV file", "Record via microphone"],
    horizontal=True
)

if input_method == "Upload WAV file":
    uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])
    audio_file = uploaded_file
elif input_method == "Record via microphone":
    recorded_audio = st.audio_input("Record your speech (click to start recording)")
    audio_file = recorded_audio

# Sidebar — model selection
with st.sidebar:
    st.header("⚙️ Settings")
    use_hybrid = st.toggle(
        "Use Hybrid Model (CNN + Features)",
        value=False,
        help="Requires train_hybrid.py to have been run. Typically 10–15% more accurate.",
    )
    model_label = "Hybrid (CNN + Handcrafted)" if use_hybrid else "Baseline (Handcrafted only)"
    st.caption(f"Active model: **{model_label}**")

    if not model_exists(use_hybrid):
        cmd = (
            "python src/train_hybrid.py --data_dir /path/to/CREMA-D [--augment]"
            if use_hybrid
            else "python src/train_model.py --data_dir /path/to/CREMA-D"
        )
        st.warning(f"⚠️ Model not found.\n\nRun:\n```\n{cmd}\n```")

if audio_file and model_exists(use_hybrid):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_file.read())
        tmp_path = tmp.name

    with st.spinner("Analyzing audio …"):
        try:
            from predict import predict
            result = predict(tmp_path, use_hybrid=use_hybrid, verbose=False)

            # Row 1: result + visualisation
            col1, col2 = st.columns([1, 2])

            with col1:
                level = result["confidence_level"]
                icon = confidence_color(level)
                st.metric(
                    label="Confidence Level",
                    value=f"{icon} {level}",
                    delta=f"Score: {result['confidence_score']:.2f}",
                )
                st.subheader("Class Probabilities")
                for lbl, prob in result["label_probabilities"].items():
                    st.progress(prob, text=f"{lbl}: {prob:.2f}")

            with col2:
                audio, sr = librosa.load(tmp_path, sr=22050, mono=True)
                st.pyplot(plot_waveform_and_spectrogram(audio, sr))

            st.divider()

            # Row 2: speech stats
            c1, c2, c3, c4 = st.columns(4)
            pa = result["pause_analysis"]
            c1.metric("Pause Count", pa["pause_count"])
            c1.metric("Avg Pause", f"{pa['avg_pause_duration_sec']:.2f}s")
            c1.metric("Pause Ratio", f"{pa['pause_ratio']:.1%}")

            sa = result["stutter_analysis"]
            c2.metric("Stutter Count", sa["stutter_count"])
            c2.metric("Short Pauses", sa["short_pause_count"])
            c2.metric("Repetition Rate", f"{sa['repetition_rate']:.3f}/s")

            vol = result["volume"]
            c3.metric("Volume", vol["label"])
            c3.metric("Mean RMS", f"{vol['mean_rms']:.4f}")

            c4.metric("Speech Rate", f"{result['speech_rate_syllables_per_sec']} syl/s")
            c4.metric("Model", result["model"].capitalize())

        except Exception as e:
            st.error(f"Analysis failed: {e}")
            import traceback
            st.code(traceback.format_exc())
        finally:
            os.unlink(tmp_path)

elif audio_file and not model_exists(use_hybrid):
    st.info("Please train the selected model first. See sidebar for instructions.")