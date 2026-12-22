import gradio as gr
import os
import math
import ipaddress
import logging
import re
from collections import Counter
from urllib.parse import urlparse

import joblib
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Final_XGBoost_Model.joblib")
model_bundle = joblib.load(MODEL_PATH)

# Keep this feature-extraction logic aligned with the training pipeline.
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
        ipaddress.ip_address(host)
        is_ip = 1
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


def validate_url(raw_url):
    """Validate URL syntax before sending it to the feature extractor."""
    if not raw_url or not raw_url.strip():
        return None, "Please enter a URL before starting the scan."

    candidate = raw_url.strip()

    if any(ch.isspace() for ch in candidate):
        return None, "The URL contains spaces. Please check it and try again."

    if any(ord(ch) < 32 for ch in candidate):
        return None, "The URL contains invalid control characters."

    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate

    try:
        parsed = urlparse(candidate)
        hostname = parsed.hostname
        # Accessing .port also detects malformed port values.
        _ = parsed.port
    except ValueError:
        return None, "This URL appears to be malformed. Please check its format."

    if parsed.scheme not in ("http", "https") or not hostname:
        return None, "Please enter a complete web address, such as https://example.com."

    # Accept IP addresses, otherwise validate domain labels.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        try:
            ascii_host = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            return None, "The domain name could not be recognised."

        if len(ascii_host) > 253 or "." not in ascii_host:
            return None, "Please enter a valid domain name, such as example.com."

        labels = ascii_host.rstrip(".").split(".")
        label_pattern = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
        if not labels or any(not label_pattern.fullmatch(label) for label in labels):
            return None, "The domain name contains invalid characters or formatting."

    return candidate, None


def check_url(raw_url):
    valid_url, error = validate_url(raw_url)
    if error:
        return (
            "### URL not analysed\n" + error,
            None,
            "Correct the address and try again. No model prediction was made."
        )

    try:
        features = extract_url_features(valid_url)
        input_data = pd.DataFrame([features])[model_bundle["features"]]

        probabilities = model_bundle["model"].predict_proba(input_data)[0]
        threshold = float(model_bundle["threshold"])
        phishing_probability = float(probabilities[1])
        prediction = int(phishing_probability >= threshold)

        if prediction == 1:
            status = "### ⚠️ Potential phishing URL"
            explanation = (
                "The model classified this URL as potentially phishing. "
                "Avoid entering personal information unless you have independently verified the website."
            )
        else:
            status = "### ✅ Likely legitimate URL"
            explanation = (
                "The model did not identify this URL as phishing based on the features it analysed. "
                "This result does not guarantee that the website is safe."
            )

        scores = {
            "Likely legitimate": float(probabilities[0]),
            "Potential phishing": phishing_probability
        }
        details = (
            f"**Analysed address:** `{valid_url}`\n\n"
            f"**Decision threshold:** {threshold:.6f}\n\n"
            f"**Features analysed:** {len(model_bundle['features'])}"
        )
        return status + "\n\n" + explanation, scores, details

    except Exception:
        logger.exception("URL analysis failed")
        return (
            "### Analysis could not be completed\nSomething went wrong while processing this URL. Please try again.",
            None,
            "The application could not complete the prediction. No technical details or internal errors are displayed."
        )


custom_css = """
.gradio-container {
    max-width: 1120px !important;
    margin: auto !important;
}
#hero {
    text-align: center;
    padding: 28px 12px 12px 12px;
}
#hero h1 {
    font-size: 2.35rem;
    font-weight: 750;
    letter-spacing: -0.04em;
}
#hero p {
    color: #aeb8c7;
    font-size: 1.02rem;
}
#scan-card {
    border: 1px solid #394150;
    border-radius: 18px;
    padding: 22px;
}
#scan-button {
    min-height: 48px;
    font-weight: 700;
}
#result-card {
    border: 1px solid #394150;
    border-radius: 18px;
    padding: 18px;
    min-height: 180px;
}
#disclaimer {
    color: #aeb8c7;
    font-size: 0.88rem;
}
footer {display:none !important;}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="orange",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="Smart Phishing Detection System"
) as app:
    gr.Markdown(
        """
        <div id="hero">
          <h1>🛡️ Smart Phishing Detection</h1>
          <p>Analyse URL characteristics with a machine-learning model.</p>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=6):
            with gr.Group(elem_id="scan-card"):
                gr.Markdown("## URL scanner")
                url_input = gr.Textbox(
                    label="Website address",
                    placeholder="https://example.com",
                    lines=1,
                    max_lines=1
                )
                with gr.Row():
                    clear_button = gr.Button("Clear", variant="secondary")
                    scan_button = gr.Button("Analyse URL", variant="primary", elem_id="scan-button")
                gr.Markdown(
                    "Enter a web address to assess its potential phishing risk. "
                    "The application analyses URL-based features; it does not certify website safety."
                )

        with gr.Column(scale=5):
            with gr.Group(elem_id="result-card"):
                gr.Markdown("## Detection result")
                result_output = gr.Markdown(
                    "Your analysis will appear here after you submit a URL."
                )
                probability_output = gr.Label(
                    label="Model probability",
                    num_top_classes=2
                )
                technical_output = gr.Markdown(
                    "The model has not analysed a URL yet."
                )

    gr.Markdown(
        """
        ---
        ## How it works
        1. **URL input** — enter the website address you want to analyse.
        2. **Feature extraction** — the application calculates 22 numerical characteristics of the URL.
        3. **Machine-learning analysis** — the trained XGBoost model evaluates the extracted features.
        4. **Prediction** — the application displays the predicted class and phishing probability.

        ## About this system
        This academic prototype uses a trained XGBoost classifier and 22 numerical URL features.
        The prediction is based on URL characteristics and does not involve a guarantee that a website is safe.

        <div id="disclaimer">
        <strong>Security notice:</strong> A “Likely legitimate” result is not a safety certification.
        Do not enter passwords, payment details or other sensitive information on unfamiliar websites
        solely because of this prediction.
        </div>
        """
    )

    scan_button.click(
        fn=check_url,
        inputs=url_input,
        outputs=[result_output, probability_output, technical_output]
    )
    url_input.submit(
        fn=check_url,
        inputs=url_input,
        outputs=[result_output, probability_output, technical_output]
    )
    clear_button.click(
        fn=lambda: ("", "Your analysis will appear here after you submit a URL.", None,
                    "The model has not analysed a URL yet."),
        inputs=None,
        outputs=[url_input, result_output, probability_output, technical_output]
    )

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
