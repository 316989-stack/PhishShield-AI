
import streamlit as st
import joblib
import re

# --------------------------------
# LOAD PHISHSHIELD AI MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("phishshield_model.joblib")

model = load_model()

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="PhishShield AI",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ PhishShield AI")
st.subheader("AI-Powered Phishing Detection")

st.write(
    "Analyze suspicious emails and learn how to "
    "recognize potential phishing attempts."
)

st.warning(
    "Educational tool only. Predictions are estimates, "
    "not guarantees of message safety."
)

# --------------------------------
# USER INPUT
# --------------------------------

st.header("Email Analysis")

subject = st.text_input("Email Subject")

sender = st.text_input("Sender Email (Optional)")

message = st.text_area(
    "Paste the Email Message",
    height=200,
    placeholder="Paste your email text here..."
)

urls = st.text_area(
    "Displayed URLs (Optional)",
    placeholder="Paste displayed URLs here. Do not open them."
)

# --------------------------------
# RULE-BASED WARNING CHECKS
# --------------------------------

def find_warnings(text, sender_text, url_text):

    warnings = []

    combined = (text + " " + sender_text + " " + url_text).lower()

    urgency_words = [
        "immediately",
        "urgent",
        "act now",
        "account suspended",
        "expires today",
        "final warning"
    ]

    credential_words = [
        "password",
        "verify your account",
        "login details",
        "enter your credentials",
        "security code"
    ]

    payment_words = [
        "gift card",
        "wire transfer",
        "payment failed",
        "send money",
        "bank details"
    ]

    if any(word in combined for word in urgency_words):
        warnings.append(
            "Urgent or threatening language detected."
        )

    if any(word in combined for word in credential_words):
        warnings.append(
            "Possible request for passwords or account credentials."
        )

    if any(word in combined for word in payment_words):
        warnings.append(
            "Financial or payment-related language detected."
        )

    # Check displayed URLs without opening them

    shortened_domains = [
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "is.gd"
    ]

    if any(domain in url_text.lower() for domain in shortened_domains):
        warnings.append(
            "A shortened URL was provided. Its destination is not visible."
        )

    if re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", url_text):
        warnings.append(
            "A URL containing an IP address was detected."
        )

    if "http://" in url_text.lower():
        warnings.append(
            "A non-encrypted HTTP URL was provided."
        )

    return warnings

# --------------------------------
# ANALYZE EMAIL
# --------------------------------

if st.button("🔍 Analyze Email", use_container_width=True):

    if not subject.strip() and not message.strip():
        st.error("Please enter an email subject or message.")

    else:

        # Model analyzes subject and body
        email_text = subject + " " + message

        prediction = model.predict([email_text])[0]

        probabilities = model.predict_proba([email_text])[0]

        classes = list(model.classes_)

        phishing_probability = probabilities[
            classes.index("Phishing")
        ]

        risk_percentage = phishing_probability * 100

        warnings = find_warnings(
            email_text,
            sender,
            urls
        )

        # --------------------------------
        # RISK LEVEL
        # --------------------------------

        if risk_percentage >= 75:
            risk = "HIGH"
            st.error("🚨 HIGH RISK: Potential Phishing")

        elif risk_percentage >= 35 or warnings:
            risk = "MEDIUM"
            st.warning("⚠️ MEDIUM RISK: Review Carefully")

        else:
            risk = "LOW"
            st.success("✅ LOW RISK: No Strong Warning Detected")

        # --------------------------------
        # RESULTS
        # --------------------------------

        st.header("Analysis Results")

        st.write("**AI Prediction:**", prediction)

        st.write("**Estimated phishing probability:**")

        st.progress(float(phishing_probability))

        st.write(f"{risk_percentage:.1f}%")

        st.write("**Risk Level:**", risk)

        # --------------------------------
        # WARNING SIGNS
        # --------------------------------

        st.subheader("Warning Signs")

        if warnings:

            for warning in warnings:
                st.write("⚠️", warning)

        else:

            st.write(
                "No warning patterns from our current "
                "rule-based checks were detected."
            )

        # --------------------------------
        # RECOMMENDATIONS
        # --------------------------------

        st.subheader("Recommended Safe Actions")

        st.write("- Do not click unexpected links.")
        st.write("- Never share your password or security codes.")
        st.write("- Verify the sender through an official channel.")
        st.write("- Contact the organization using its official website.")
        st.write("- Report suspicious messages to your IT administrator.")

        st.caption(
            "The machine-learning prediction and rule-based "
            "warnings are separate checks. Neither guarantees "
            "that a message is safe or malicious."
        )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "PhishShield AI | SkillsUSA Career Pathways "
    "| Digital Technology"
)
