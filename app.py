import gradio as gr
import os
import pandas as pd
import joblib
import re
import math
from collections import Counter
from urllib.parse import urlparse

model_bundle = joblib.load(os.path.join(os.path.dirname(__file__), "Final_XGBoost_Model.joblib"))

def extract_url_features(url):
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    host = parsed.hostname or ""
    path = parsed.path or "/"
    query = parsed.query or ""

    try:
        import ipaddress
        is_ip = int(bool(ipaddress.ip_address(host)))
    except:
        is_ip = 0

    parts = host.split(".")
    tld = ".".join(parts[-2:]) if len(parts) >= 2 else host
    dom = host
    dom_len = len(dom)
    tld_len = len(tld)
    subdom_cnt = max(0, len(parts) - 2)

    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    special = sum(not c.isalnum() for c in url)

    length = len(url)
    entropy = 0
    if length:
        counts = Counter(url)
        entropy = -sum((n/length)*math.log2(n/length) for n in counts.values())

    features = {
        "url_len": length,
        "dom_len": dom_len,
        "is_ip": is_ip,
        "tld_len": tld_len,
        "subdom_cnt": subdom_cnt,
        "letter_cnt": letters,
        "digit_cnt": digits,
        "special_cnt": special,
        "eq_cnt": url.count("="),
        "qm_cnt": url.count("?"),
        "amp_cnt": url.count("&"),
        "dot_cnt": url.count("."),
        "dash_cnt": url.count("-"),
        "under_cnt": url.count("_"),
        "letter_ratio": letters/length if length else 0,
        "digit_ratio": digits/length if length else 0,
        "spec_ratio": special/length if length else 0,
        "is_https": int(parsed.scheme == "https"),
        "slash_cnt": url.count("/"),
        "entropy": entropy,
        "path_len": len(path),
        "query_len": len(query)
    }

    return features

def check_url(url):
    if not url or not url.strip():
        return "Please enter a URL.", ""

    try:
        features = extract_url_features(url)
        input_data = pd.DataFrame([features])[model_bundle["features"]]

        probabilities = model_bundle["model"].predict_proba(input_data)[0]
        threshold = model_bundle["threshold"]
        prediction = int(probabilities[1] >= threshold)

        if prediction == 1:
            result = "⚠️ POTENTIAL PHISHING URL"
        else:
            result = "✅ LIKELY LEGITIMATE URL"

        details = f"Phishing probability: {probabilities[1]*100:.2f}%"
        return result, details

    except Exception as e:
        return "Error processing URL.", str(e)

app = gr.Interface(
    fn=check_url,
    inputs=gr.Textbox(label="Enter a URL", placeholder="https://example.com"),
    outputs=[
        gr.Textbox(label="Detection Result"),
        gr.Textbox(label="Probability")
    ],
    title="Smart Phishing Detection System",
    description="Enter a URL to assess its potential phishing risk using machine learning."
)

app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
