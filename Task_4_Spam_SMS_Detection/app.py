"""Interactive Streamlit Demo for Task 4: Spam SMS Detection."""

import re
from pathlib import Path
import joblib
import streamlit as st

from src.preprocess import preprocess_sms

st.set_page_config(page_title="Spam SMS Detector", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #0F1117; color: #E6EDF3; }
    .result-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 14px 0;
    }
    .badge-spam { font-size: 28px; font-weight: 700; color: #F85149; }
    .badge-warn { font-size: 28px; font-weight: 700; color: #D29922; }
    .badge-ham  { font-size: 28px; font-weight: 700; color: #3FB950; }
    .signal-pill {
        display: inline-block;
        background-color: #21262D;
        border: 1px solid #30363D;
        border-radius: 6px;
        padding: 4px 10px;
        margin: 4px 6px 4px 0;
        font-size: 13px;
        color: #E6EDF3;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "models" / "spam_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


PRESETS = {
    "Custom Message": "",
    "Spam — Prize / Cash Winner": "URGENT! You have won a £2,000 cash prize! Text CLAIM to 87121 now to receive your reward. T&Cs apply 18+",
    "Spam — Account Verification Phish": "Your bank account has been temporarily suspended. Click www.secure-verify-login.com immediately or call 08001956669 to unlock.",
    "Spam — Free Ringtone / Promo": "Free entry in 2 a wkly comp to win FA Cup final tkts! Text WIN to 80082 for your FREE ringtone & bonus code.",
    "Legitimate — Friend Meetup": "Hey, are we still meeting near the library at 6pm? Let me know if you want me to bring the project notes.",
    "Legitimate — Family Reminder": "Don't forget to pick up milk and bread on your way home tonight. Dinner will be ready around 8.",
}

st.title("🛡️ Spam SMS Detection")
st.caption("CodSoft ML Internship — Task 4 | TF-IDF (Unigrams + Bigrams) + Calibrated Linear SVM (99.03% Accuracy, 0.9981 ROC-AUC)")

choice = st.selectbox("Load a sample SMS or type your own:", list(PRESETS.keys()))
message = st.text_area("SMS Message", value=PRESETS[choice], height=130, placeholder="Paste or type an SMS message here...")
threshold = st.slider("Spam Detection Threshold", 0.15, 0.85, 0.50, 0.01)

if st.button("Analyze SMS", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter an SMS message to analyze.")
    elif not MODEL_PATH.exists():
        st.error(f"Model file not found at {MODEL_PATH}. Run `python src/train.py` first.")
    else:
        pipe = load_model()
        cleaned = preprocess_sms(message)
        spam_prob = float(pipe.predict_proba([cleaned])[0, 1])
        ham_prob = 1.0 - spam_prob

        if spam_prob >= threshold:
            css_cls, verdict = "badge-spam", "SPAM DETECTED"
        elif spam_prob >= 0.25:
            css_cls, verdict = "badge-warn", "SUSPICIOUS (BELOW THRESHOLD)"
        else:
            css_cls, verdict = "badge-ham", "LEGITIMATE (HAM)"

        st.markdown(
            f'<div class="result-card">'
            f'<div>Classification Verdict (Threshold {threshold:.2f})</div>'
            f'<div class="{css_cls}">{verdict}</div>'
            f'<div style="margin-top:6px;">Spam Probability: <strong>{spam_prob*100:.2f}%</strong> &nbsp;|&nbsp; Legitimate Probability: <strong>{ham_prob*100:.2f}%</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.progress(min(max(spam_prob, 0.0), 1.0))

        # Inspect interpretable structural signals
        signals = []
        if re.search(r"http\S+|www\.\S+|\.com", message, re.IGNORECASE):
            signals.append("Contains URL / web link")
        if re.search(r"\b\d{5,}\b", message):
            signals.append("Contains phone number / shortcode")
        if re.search(r"[£$€]", message):
            signals.append("Contains currency symbol (£/$/€)")
        if re.search(r"\b(free|win|won|winner|prize|claim|urgent|cash|txt|call|guaranteed)\b", message, re.IGNORECASE):
            signals.append("Promotional / urgency keywords detected")
        if len(message) >= 120:
            signals.append(f"Long SMS ({len(message)} chars — spam averages 138 chars)")
        if not signals:
            signals.append("No common spam structural patterns detected")

        st.subheader("Detected Message Signals")
        st.markdown("".join(f'<span class="signal-pill">{s}</span>' for s in signals), unsafe_allow_html=True)
