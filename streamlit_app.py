"""
streamlit_app.py
Interactive web app for Speech Confidence Analysis.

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

@st.cache_resource
def load_model_and_scaler():
    import joblib
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    model_path = os.path.join(models_dir, "confidence_model.pkl")
    scaler_path = os.path.join(models_dir, "scaler.pkl")
    if not os.path.exists(model_path):
        return None, None
    return joblib.load(model_path), joblib.load(scaler_path)


def plot_waveform(audio, sr):
    fig, ax = plt.subplots(figsize=(8, 2))
    librosa.display.waveshow(audio, sr=sr, ax=ax, color="#4F8BF9")
    ax.set_title("Waveform", fontsize=11)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def confidence_color(level):
    return {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(level, "⚪")


# ── UI ───────────────────────────────────────────────────────────────────────

st.title("🎙️ Speech Confidence Analyzer")
st.markdown(
    "Upload a **.wav** audio file to predict the speaker's **confidence level** "
    "along with pause, volume, and stutter analysis."
)

model, scaler = load_model_and_scaler()
if model is None:
    st.warning(
        "⚠️ No trained model found. Please run `python src/train_model.py --data_dir /path/to/CREMA-D` first."
    )

uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])

if uploaded_file and model:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Analyzing audio …"):
        try:
            from predict import predict
            result = predict(tmp_path, verbose=False)

            col1, col2 = st.columns([1, 2])

            with col1:
                level = result["confidence_level"]
                icon = confidence_color(level)
                st.metric(
                    label="Confidence Level",
                    value=f"{icon} {level}",
                    delta=f"Score: {result['confidence_score']:.2f}",
                )

                st.subheader("Probabilities")
                for lbl, prob in result["label_probabilities"].items():
                    st.progress(prob, text=f"{lbl}: {prob:.2f}")

            with col2:
                # Waveform
                audio, sr = librosa.load(tmp_path, sr=22050, mono=True)
                st.pyplot(plot_waveform(audio, sr))

            st.divider()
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

        except Exception as e:
            st.error(f"Analysis failed: {e}")
        finally:
            os.unlink(tmp_path)

elif uploaded_file and model is None:
    st.info("Please train a model first before uploading audio.")
