import gradio as gr
import os
import pandas as pd
import joblib
import re
import math
import ipaddress
from collections import Counter
from urllib.parse import urlparse

model_bundle = joblib.load(os.path.join(os.path.dirname(__file__), "Final_XGBoost_Model.joblib"))

def extract_url_features(url):
    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or "/"
    query = parsed.query or ""

    clean_host = host[4:] if host.startswith("www.") else host

    multi_suffixes = {
        "co.uk", "org.uk", "ac.uk", "gov.uk",
        "com.au", "net.au", "org.au", "edu.au",
        "co.jp", "ne.jp", "com.br", "com.cn",
        "co.nz", "com.mx"
    }

    parts = clean_host.split(".")

    if len(parts) >= 2:
        last_two = ".".join(parts[-2:])
        last_three = ".".join(parts[-3:]) if len(parts) >= 3 else ""

        if last_two in multi_suffixes:
            domain = ".".join(parts[-3:]) if len(parts) >= 3 else clean_host
            tld = last_two
        elif last_three in multi_suffixes:
            domain = last_three
            tld = ".".join(parts[-2:])
        else:
            domain = ".".join(parts[-2:])
            tld = parts[-1]
    else:
        domain = clean_host
        tld = ""

    subdom_cnt = max(0, len(host.split(".")) - len(domain.split(".")))

    letter_cnt = sum(c.isalpha() for c in url)
    digit_cnt = sum(c.isdigit() for c in url)
    special_cnt = sum(not c.isalnum() for c in url)

    url_len = len(url)
    dom_len = len(domain)
    tld_len = len(tld)

    try:
        is_ip = int(bool(ipaddress.ip_address(host)))
    except ValueError:
        is_ip = 0

    eq_cnt = url.count("=")
    qm_cnt = url.count("?")
    amp_cnt = url.count("&")
    dot_cnt = url.count(".")
    dash_cnt = url.count("-")
    under_cnt = url.count("_")

    letter_ratio = letter_cnt / url_len if url_len else 0
    digit_ratio = digit_cnt / url_len if url_len else 0
    spec_ratio = special_cnt / url_len if url_len else 0

    is_https = int(parsed.scheme == "https")
    slash_cnt = url.count("/")
    path_len = len(path)
    query_len = len(query)

    counts = Counter(url)
    entropy = -sum(
        (count / url_len) * math.log2(count / url_len)
        for count in counts.values()
    ) if url_len else 0

    return {
        "url_len": url_len,
        "dom_len": dom_len,
        "is_ip": is_ip,
        "tld_len": tld_len,
        "subdom_cnt": subdom_cnt,
        "letter_cnt": letter_cnt,
        "digit_cnt": digit_cnt,
        "special_cnt": special_cnt,
        "eq_cnt": eq_cnt,
        "qm_cnt": qm_cnt,
        "amp_cnt": amp_cnt,
        "dot_cnt": dot_cnt,
        "dash_cnt": dash_cnt,
        "under_cnt": under_cnt,
        "letter_ratio": letter_ratio,
        "digit_ratio": digit_ratio,
        "spec_ratio": spec_ratio,
        "is_https": is_https,
        "slash_cnt": slash_cnt,
        "entropy": entropy,
        "path_len": path_len,
        "query_len": query_len
    }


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
