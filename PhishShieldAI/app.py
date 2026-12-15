
import streamlit as st
import pandas as pd
import joblib
import re
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PhishShield AI Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    .dashboard-header {
        background: linear-gradient(120deg, #10243e, #174b72);
        padding: 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 22px;
    }

    .dashboard-header h1 {
        color: white;
        margin-bottom: 5px;
    }

    .dashboard-header p {
        color: #dce8f5;
    }

    .section-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e4e9f0;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e4e9f0;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("phishshield_model.joblib")


@st.cache_data
def load_dataset():
    data = pd.read_csv("phishshield_training_dataset.csv")

    required = ["subject", "body", "label"]

    for column in required:
        if column not in data.columns:
            raise ValueError(f"Missing CSV column: {column}")

    data["subject"] = data["subject"].fillna("").astype(str)
    data["body"] = data["body"].fillna("").astype(str)

    data["text"] = data["subject"] + " " + data["body"]

    data["label"] = (
        data["label"].astype(str).str.strip().str.lower()
    )

    data["label"] = data["label"].map({
        "phishing": "Phishing",
        "legitimate": "Legitimate"
    })

    data = data.dropna(subset=["label"])
    data = data[data["text"].str.strip() != ""]

    return data


try:
    model = load_model()
    data = load_dataset()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="dashboard-header">
    <h1>🛡️ PhishShield AI</h1>
    <p>Cybersecurity Intelligence and Phishing Detection Platform</p>
    <p>Artificial Intelligence | Machine Learning | Email Security</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ PhishShield AI")

st.sidebar.caption("CYBERSECURITY PLATFORM")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Email Scanner",
        "Model Performance",
        "Scan History"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Project Information**")
st.sidebar.write("Project: PhishShield AI")
st.sidebar.write("Category: Cybersecurity")
st.sidebar.write("Technology: Machine Learning")
st.sidebar.write("Model: Logistic Regression")

st.sidebar.divider()

st.sidebar.caption(
    "Educational cybersecurity project. "
    "Predictions are not guarantees of email safety."
)


# ==========================================
# 6. MODEL EVALUATION
# ==========================================

# Recreate the original 80/20 testing split.
# This matches the random_state and stratification
# used when the model was originally trained.

X = data["text"]
y = data["label"]

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    test_predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, test_predictions)

    precision = precision_score(
        y_test,
        test_predictions,
        pos_label="Phishing",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        pos_label="Phishing",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        pos_label="Phishing",
        zero_division=0
    )

except Exception as error:
    st.error(f"Model evaluation failed: {error}")
    st.stop()


# ==========================================
# 7. WARNING DETECTION
# ==========================================

def find_warnings(text, sender_text, url_text):

    warnings = []

    combined = (
        text + " " + sender_text + " " + url_text
    ).lower()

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
            "Possible request for passwords or credentials."
        )

    if any(word in combined for word in payment_words):
        warnings.append(
            "Financial or payment-related language detected."
        )

    shortened_domains = [
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "is.gd"
    ]

    if any(domain in url_text.lower() for domain in shortened_domains):
        warnings.append(
            "A shortened URL was provided."
        )

    if re.search(
        r"https?://\d{1,3}(?:\.\d{1,3}){3}",
        url_text
    ):
        warnings.append(
            "A URL containing an IP address was detected."
        )

    if "http://" in url_text.lower():
        warnings.append(
            "A non-encrypted HTTP URL was provided."
        )

    return warnings


# ==========================================
# 8. EMAIL ANALYSIS FUNCTION
# ==========================================

def analyze_email(subject, message, sender, urls):

    email_text = subject + " " + message

    prediction = model.predict([email_text])[0]

    probabilities = model.predict_proba([email_text])[0]

    classes = list(model.classes_)

    phishing_probability = float(
        probabilities[classes.index("Phishing")]
    )

    risk_percentage = phishing_probability * 100

    warnings = find_warnings(
        email_text,
        sender,
        urls
    )

    if risk_percentage >= 75:
        risk = "HIGH"

    elif risk_percentage >= 35 or warnings:
        risk = "MEDIUM"

    else:
        risk = "LOW"

    return {
        "subject": subject,
        "prediction": prediction,
        "probability": risk_percentage,
        "risk": risk,
        "warnings": warnings,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


# ==========================================
# 9. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.header("Dashboard Overview")

    st.write(
        "Monitor PhishShield AI's dataset, "
        "model performance, and detection capabilities."
    )

    total_emails = len(data)

    phishing_count = int(
        (data["label"] == "Phishing").sum()
    )

    legitimate_count = int(
        (data["label"] == "Legitimate").sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Training Emails",
        total_emails
    )

    col2.metric(
        "Phishing Examples",
        phishing_count
    )

    col3.metric(
        "Legitimate Examples",
        legitimate_count
    )

    col4.metric(
        "Test Accuracy",
        f"{accuracy:.1%}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Dataset Distribution")

        distribution = pd.DataFrame({
            "Email Category": [
                "Phishing",
                "Legitimate"
            ],
            "Number of Emails": [
                phishing_count,
                legitimate_count
            ]
        })

        st.bar_chart(
            distribution.set_index("Email Category")
        )

    with right:

        st.subheader("Model Performance")

        performance = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Score": [
                accuracy,
                precision,
                recall,
                f1
            ]
        })

        st.bar_chart(
            performance.set_index("Metric")
        )

    st.divider()

    st.subheader("How PhishShield AI Works")

    step1, step2, step3 = st.columns(3)

    step1.markdown("""
    **1. Email Input**

    The user provides an email subject,
    message, sender, and optional URL.
    """)

    step2.markdown("""
    **2. AI Analysis**

    The machine-learning model analyzes
    the subject and message.
    """)

    step3.markdown("""
    **3. Risk Assessment**

    PhishShield displays its prediction,
    estimated probability, and warnings.
    """)


# ==========================================
# 10. EMAIL SCANNER PAGE
# ==========================================

elif page == "Email Scanner":

    st.header("🔍 Email Security Scanner")

    st.write(
        "Enter a fictional or authorized email "
        "to analyze its potential phishing risk."
    )

    with st.form("email_analysis_form"):

        subject = st.text_input("Email Subject")

        sender = st.text_input(
            "Sender Email (Optional)"
        )

        message = st.text_area(
            "Email Message",
            height=200
        )

        urls = st.text_area(
            "Displayed URLs (Optional)",
            height=90
        )

        submitted = st.form_submit_button(
            "🔍 Analyze Email",
            use_container_width=True
        )

    if submitted:

        if not subject.strip() and not message.strip():

            st.error(
                "Please enter an email subject or message."
            )

        else:

            result = analyze_email(
                subject,
                message,
                sender,
                urls
            )

            st.session_state.setdefault(
                "scan_history", []
            )

            st.session_state.scan_history.insert(
                0,
                result
            )

            st.session_state.last_analysis = result

    if "last_analysis" in st.session_state:

        result = st.session_state.last_analysis

        st.divider()

        st.subheader("Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "AI Prediction",
            result["prediction"]
        )

        col2.metric(
            "Phishing Probability",
            f"{result['probability']:.1f}%"
        )

        col3.metric(
            "Risk Level",
            result["risk"]
        )

        st.progress(
            result["probability"] / 100
        )

        if result["risk"] == "HIGH":

            st.error(
                "HIGH RISK: Potential phishing detected."
            )

        elif result["risk"] == "MEDIUM":

            st.warning(
                "MEDIUM RISK: Review this email carefully."
            )

        else:

            st.success(
                "LOW RISK: No strong warning detected."
            )

        st.subheader("Warning Signs")

        if result["warnings"]:

            for warning in result["warnings"]:
                st.warning(warning)

        else:

            st.info(
                "No warning patterns from the current "
                "security checks were detected."
            )

        st.subheader("Recommended Safe Actions")

        st.write("- Do not click unexpected links.")
        st.write("- Never share passwords or security codes.")
        st.write("- Verify the sender through an official channel.")
        st.write("- Use an organization's official website.")
        st.write("- Report suspicious messages to IT staff.")

        st.caption(
            "The sender and URL checks are rule-based. "
            "They are not inputs to the machine-learning model. "
            "A low-risk result does not guarantee safety."
        )


# ==========================================
# 11. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.header("📊 Model Performance")

    st.write(
        "Evaluation using the original held-out "
        "20% testing dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.1%}")

    col2.metric("Precision", f"{precision:.1%}")

    col3.metric("Recall", f"{recall:.1%}")

    col4.metric("F1 Score", f"{f1:.1%}")

    st.divider()

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        labels=["Legitimate", "Phishing"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("PhishShield AI Confusion Matrix")

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    st.subheader("Evaluation Details")

    st.write(
        f"Total dataset examples: {len(data)}"
    )

    st.write(
        f"Training examples: {len(X_train)}"
    )

    st.write(
        f"Testing examples: {len(X_test)}"
    )

    st.write(
        "Split: 80% training / 20% testing"
    )

    st.write(
        "Random state: 42"
    )

    st.info(
        "These results use a synthetic dataset. "
        "Performance on real-world emails may differ. "
        "Independent testing is needed before making "
        "real-world reliability claims."
    )


# ==========================================
# 12. SCAN HISTORY PAGE
# ==========================================

elif page == "Scan History":

    st.header("📋 Email Scan History")

    st.write(
        "Review email analyses completed during "
        "the current application session."
    )

    history = st.session_state.get(
        "scan_history", []
    )

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df[
                [
                    "time",
                    "subject",
                    "prediction",
                    "probability",
                    "risk"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        if st.button("Clear Scan History"):

            st.session_state.scan_history = []

            st.session_state.pop(
                "last_analysis",
                None
            )

            st.rerun()

    else:

        st.info(
            "No emails have been analyzed during "
            "this session yet."
        )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <b>🛡️ PhishShield AI</b><br>
        SkillsUSA Career Pathways | Digital Technology<br>
        AI-Powered Cybersecurity Education Project
    </div>
    """,
    unsafe_allow_html=True
)
