import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from urllib.parse import urlparse
import ipaddress
import re

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="PhishCat AI",
    page_icon="🐱",
    layout="wide"
)

# =========================
# FILE PATHS
# =========================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "Website Phishing.csv"
IMAGE_FILE = BASE_DIR / "phishcat.jpg.jpg"

# =========================
# DESIGN
# =========================

st.markdown("""
<style>

.stApp {
    background-color: #071426;
    color: white;
}

h1, h2, h3 {
    color: #38bdf8 !important;
}

.stButton > button {
    background-color: #0284c7;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #0369a1;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #0f172a;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD DATA AND TRAIN MODEL
# =========================

@st.cache_resource
def load_model():

    df = pd.read_csv(DATA_FILE)

    if "Result" not in df.columns:
        raise ValueError("Result column not found in dataset")

    X = df.drop(columns=["Result"])
    y = df["Result"]

    X = X.select_dtypes(include=["number"])

    if X.empty:
        raise ValueError("No numeric features found")

    features = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    labels = sorted(y.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    return df, model, features, accuracy, report, matrix, labels


try:
    df, model, features, accuracy, report, matrix, labels = load_model()

except Exception as exc:

    st.error(f"Could not load dataset/model: {exc}")
    st.info("Put Website Phishing.csv beside app.py.")
    st.stop()

# =========================
# SIDEBAR
# =========================

st.sidebar.title("🐱 PhishCat AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔎 URL Scanner",
        "🤖 AI Detection",
        "🛡️ Security Analysis",
        "📊 Dashboard"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("AI Model Loaded Successfully")

# =========================
# HOME
# =========================

if page == "🏠 Home":

    st.title("🐱 PhishCat AI")

    st.subheader(
        "Smart Phishing Website Detection System"
    )

    if IMAGE_FILE.exists():

       st.image(
    r"D:\خلفياتى\phishcat.jpg.jpg",
    width=450
)
        

    else:

        st.warning(
            "Cat image not found. Put phishcat.jpg.jpg beside app.py."
        )

    st.markdown("""
    ### Welcome to PhishCat AI!

    Your intelligent assistant for detecting
    suspicious and phishing websites.

    ### Features

    🔎 **URL Scanner**
    - Analyze suspicious URL patterns.

    🤖 **AI Detection**
    - Detect phishing using Machine Learning.

    🛡️ **Security Analysis**
    - Learn about common phishing threats.

    📊 **Dashboard**
    - Explore dataset statistics and model performance.
    """)

    st.info(
        "Stay alert. Think before you click!"
    )

# =========================
# URL SCANNER
# =========================

elif page == "🔎 URL Scanner":

    st.title("🔎 URL Scanner")

    st.write(
        "Enter a website URL to check for suspicious patterns."
    )

    url = st.text_input(
        "Website URL",
        placeholder="https://example.com"
    )

    if st.button("Scan URL"):

        if not url.strip():

            st.warning("Please enter a URL.")

        else:

            score = 0
            warnings = []

            parsed = urlparse(url.strip())

            if not parsed.scheme:
                parsed = urlparse("https://" + url.strip())

            hostname = parsed.hostname or ""

            if not hostname or "." not in hostname:

                st.error("Please enter a valid website URL.")

            else:

                if parsed.scheme != "https":

                    score += 1
                    warnings.append(
                        "Website does not use HTTPS."
                    )

                if "@" in url:

                    score += 2
                    warnings.append(
                        "URL contains @ symbol."
                    )

                if len(url) > 75:

                    score += 1
                    warnings.append(
                        "URL is unusually long."
                    )

                suspicious_words = [
                    "verify",
                    "login",
                    "update",
                    "secure",
                    "account",
                    "password",
                    "confirm"
                ]

                found_words = [
                    word for word in suspicious_words
                    if word in url.lower()
                ]

                if found_words:

                    score += 1
                    warnings.append(
                        "URL contains words sometimes used in phishing."
                    )

                try:

                    ipaddress.ip_address(hostname)

                    score += 2
                    warnings.append(
                        "URL uses an IP address instead of a domain."
                    )

                except ValueError:
                    pass

                if score >= 3:

                    st.error(
                        "⚠️ High Risk: Suspicious URL patterns detected!"
                    )

                elif score >= 1:

                    st.warning(
                        "⚠️ Caution: Some suspicious patterns detected."
                    )

                else:

                    st.success(
                        "✅ No suspicious patterns detected by this basic scan."
                    )

                for warning in warnings:

                    st.write("⚠️", warning)

                st.info(
                    "This is a preliminary heuristic check, "
                    "not an AI prediction or proof that a website is safe."
                )

# =========================
# AI DETECTION
# =========================

elif page == "🤖 AI Detection":

    st.title("🤖 AI Phishing Detection")

    st.write(
        "Enter website feature values to predict phishing risk."
    )

    st.info(
        "This model uses dataset features, not a raw URL."
    )

    inputs = {}

    with st.form("prediction_form"):

        for feature in features:

            values = sorted(
                df[feature].dropna().unique().tolist()
            )

            if len(values) <= 10:

                inputs[feature] = st.selectbox(
                    feature,
                    options=values,
                    index=0
                )

            else:

                inputs[feature] = st.number_input(
                    feature,
                    value=float(df[feature].median())
                )

        submitted = st.form_submit_button(
            "🔍 Predict Website"
        )

    if submitted:

        input_df = pd.DataFrame(
            [inputs],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == -1:

            st.error(
                "🚨 Phishing Website Detected!"
            )

        elif prediction == 1:

            st.success(
                "✅ Model predicts a legitimate website."
            )

        else:

            st.warning(
                "⚠️ Suspicious Website Detected!"
            )

        confidence = max(probabilities) * 100

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Predictions can be wrong. Do not treat a legitimate "
            "prediction as a guarantee of safety."
        )

# =========================
# SECURITY ANALYSIS
# =========================

elif page == "🛡️ Security Analysis":

    st.title("🛡️ Security Analysis")

    st.subheader("Common Phishing Warning Signs")

    st.markdown("""
    ### 🚨 1. Suspicious Links
    Attackers may use misleading website addresses.

    ### 🔐 2. Fake Login Pages
    Phishing websites may imitate trusted services.

    ### 📧 3. Urgent Messages
    Attackers may pressure users to act immediately.

    ### 🌐 4. Unusual Domains
    Check the exact domain name before entering information.

    ### 🛡️ 5. Website Security
    HTTPS encrypts connections but does not guarantee
    that a website is legitimate.
    """)

    st.subheader("Security Recommendations")

    st.success("""
    ✅ Use multi-factor authentication.

    ✅ Avoid suspicious links.

    ✅ Verify website domain names.

    ✅ Never share passwords with unknown websites.

    ✅ Keep your browser and software updated.
    """)

# =========================
# DASHBOARD
# =========================

elif page == "📊 Dashboard":

    st.title("📊 AI Model Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Dataset Records",
            len(df)
        )

    with col2:

        st.metric(
            "Features",
            len(features)
        )

    with col3:

        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Website Classification Distribution")

    counts = df["Result"].value_counts().sort_index()

    st.bar_chart(counts)

    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {x}" for x in labels],
        columns=[f"Predicted {x}" for x in labels]
    )

    st.dataframe(matrix_df)

    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

# =========================
# FOOTER
# =========================

st.markdown("---")

st.caption(
    "🐱 PhishCat AI | Smart Phishing Detection System"
)