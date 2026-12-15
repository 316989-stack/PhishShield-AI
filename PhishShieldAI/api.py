from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress
import re

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "phishshield_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}. Put api.py beside phishshield_model.joblib."
    )

model = joblib.load(MODEL_PATH)
classes = list(model.classes_)
if "Phishing" not in classes:
    raise ValueError("The saved model does not contain the expected 'Phishing' class.")

app = FastAPI(
    title="PhishShield AI Local API",
    description="Local API for the PhishShield Chrome extension.",
    version="1.0.0",
)

# Chrome extension origins only. No credentials are enabled.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"chrome-extension://[a-p]{32}",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class EmailRequest(BaseModel):
    subject: str = Field(default="", max_length=500)
    message: str = Field(default="", max_length=12000)
    sender: str = Field(default="", max_length=500)
    urls: str = Field(default="", max_length=3000)

class URLRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)

def find_email_warnings(text: str, sender: str, urls: str) -> list[str]:
    combined = f"{text} {sender} {urls}".lower()
    warnings = []

    urgency_words = [
        "immediately", "urgent", "act now", "account suspended",
        "expires today", "final warning"
    ]
    credential_words = [
        "password", "verify your account", "login details",
        "enter your credentials", "security code"
    ]
    payment_words = [
        "gift card", "wire transfer", "payment failed",
        "send money", "bank details"
    ]

    if any(word in combined for word in urgency_words):
        warnings.append("Urgent or threatening language detected.")
    if any(word in combined for word in credential_words):
        warnings.append("Possible request for passwords or credentials.")
    if any(word in combined for word in payment_words):
        warnings.append("Financial or payment-related language detected.")

    lowered_urls = urls.lower()
    if any(domain in lowered_urls for domain in ["bit.ly", "tinyurl.com", "t.co", "is.gd"]):
        warnings.append("A shortened URL was provided.")
    if re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", urls):
        warnings.append("A URL containing an IP address was detected.")
    if "http://" in lowered_urls:
        warnings.append("A non-encrypted HTTP URL was provided.")

    return warnings

def inspect_url(raw_url: str) -> dict:
    candidate = raw_url.strip()
    if not candidate:
        raise HTTPException(status_code=400, detail="Enter a URL to check.")

    if "://" not in candidate:
        candidate = "https://" + candidate

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        # Accessing .port validates malformed port values.
        _ = parsed.port
    except ValueError:
        raise HTTPException(status_code=400, detail="That URL is not formatted correctly.")

    if parsed.scheme not in ("http", "https") or not hostname:
        raise HTTPException(status_code=400, detail="Enter a valid HTTP or HTTPS website address.")

    warnings = []
    host = hostname.lower()

    if parsed.scheme == "http":
        warnings.append("This address uses HTTP rather than HTTPS.")
    if host.startswith("xn--") or ".xn--" in host:
        warnings.append("The domain contains encoded international characters.")
    if "@" in parsed.netloc:
        warnings.append("The address contains an @ symbol, which can make the displayed destination confusing.")
    if len(host) > 50:
        warnings.append("The domain name is unusually long.")

    try:
        ipaddress.ip_address(host)
        warnings.append("The website address uses a raw IP address.")
    except ValueError:
        pass

    if any(short in host for short in ["bit.ly", "tinyurl.com", "t.co", "is.gd"]):
        warnings.append("This appears to use a URL-shortening service.")

    risk = "LOW" if not warnings else ("HIGH" if len(warnings) >= 2 else "MEDIUM")
    return {
        "url": candidate,
        "risk": risk,
        "warnings": warnings,
        "method": "rule-based URL checks (not the trained email model)",
        "time": datetime.now().isoformat(timespec="seconds"),
        "notice": "This is a basic educational check, not a reputation lookup or guarantee of safety."
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "model_classes": classes}

@app.post("/analyze-email")
def analyze_email(request: EmailRequest):
    if not request.subject.strip() and not request.message.strip():
        raise HTTPException(status_code=400, detail="Enter an email subject or message.")

    combined_text = f"{request.subject} {request.message}".strip()
    try:
        prediction = str(model.predict([combined_text])[0])
        probabilities = model.predict_proba([combined_text])[0]
        phishing_probability = float(probabilities[classes.index("Phishing")])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model analysis failed: {exc}")

    percentage = phishing_probability * 100
    warnings = find_email_warnings(combined_text, request.sender, request.urls)

    if percentage >= 75:
        risk = "HIGH"
    elif percentage >= 35 or warnings:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "prediction": prediction,
        "probability": round(percentage, 1),
        "risk": risk,
        "warnings": warnings,
        "recommended_actions": [
            "Do not click unexpected links.",
            "Never share passwords or security codes.",
            "Verify the sender through an official channel.",
            "Open the organization's known website or app yourself.",
            "Report suspicious messages to IT staff."
        ],
        "time": datetime.now().isoformat(timespec="seconds"),
        "notice": "The model analyzes the subject and message. Sender and URL warnings are rule-based. A low-risk result does not guarantee safety."
    }

@app.post("/analyze-url")
def analyze_url(request: URLRequest):
    return inspect_url(request.url)
