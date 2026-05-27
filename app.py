import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Spam Email Classifier",
    page_icon="📧",
    layout="wide"
)

# ---------------- TRAINING DATA ----------------
emails = [
    "Congratulations! You won a lottery",
    "Claim your free gift now",
    "You have won cash prize",
    "Click here to claim reward",
    "Free vacation waiting for you",
    "Win money instantly",
    "Limited offer! Get reward now",
    "Meeting scheduled tomorrow",
    "Project submission deadline",
    "Let's discuss assignment",
    "Team meeting at 5 PM",
    "Please submit your report",
    "Class starts tomorrow",
    "Lunch meeting with manager"
]

labels = [1,1,1,1,1,1,1,0,0,0,0,0,0,0]

# ---------------- MODEL TRAINING ----------------
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

# ---------------- SESSION HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- TITLE ----------------
st.title("📧 AI Spam Email Classifier")
st.markdown(
    "Analyze emails using **Machine Learning** to detect "
    "**Spam or Safe Emails**."
)

# ---------------- SIDEBAR ----------------
st.sidebar.header("📊 Dashboard")

spam_count = sum(
    1 for item in st.session_state.history
    if item["Result"] == "Spam"
)

safe_count = sum(
    1 for item in st.session_state.history
    if item["Result"] == "Safe"
)

total_checked = len(st.session_state.history)

st.sidebar.metric("Total Checked", total_checked)
st.sidebar.metric("Spam Emails", spam_count)
st.sidebar.metric("Safe Emails", safe_count)

# ---------------- EXAMPLE EMAILS ----------------
st.subheader("📌 Try Example Emails")

col1, col2 = st.columns(2)

with col1:
    if st.button("🎁 Spam Example"):
        st.session_state.example = (
            "Congratulations! You won free money"
        )

with col2:
    if st.button("📅 Safe Example"):
        st.session_state.example = (
            "Project meeting tomorrow at 5 PM"
        )

default_text = st.session_state.get(
    "example", ""
)

# ---------------- EMAIL INPUT ----------------
email_input = st.text_area(
    "Enter Email Message",
    value=default_text,
    height=150
)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📂 Upload Email File (.txt)",
    type=["txt"]
)

if uploaded_file:
    email_input = uploaded_file.read().decode("utf-8")
    st.text_area(
        "Uploaded Email Content",
        email_input,
        height=150
    )

# ---------------- BUTTONS ----------------
col1, col2 = st.columns(2)

with col1:
    analyze = st.button("🔍 Analyze Email")

with col2:
    clear = st.button("🗑 Clear")

if clear:
    st.session_state.example = ""
    st.rerun()

# ---------------- SPAM KEYWORDS ----------------
spam_keywords = [
    "win", "free", "money",
    "cash", "lottery",
    "prize", "claim",
    "reward", "offer"
]

# ---------------- ANALYSIS ----------------
if analyze and email_input:

    transformed = vectorizer.transform(
        [email_input]
    )

    prediction = model.predict(
        transformed
    )[0]

    probability = model.predict_proba(
        transformed
    )[0]

    confidence = round(
        max(probability) * 100
    )

    st.subheader("📌 Analysis Result")

    if prediction == 1:
        st.error("🚨 Spam Email Detected")
        result = "Spam"
    else:
        st.success("✅ Safe Email")
        result = "Safe"

    # ---------------- RISK LEVEL ----------------
    st.subheader("⚠ Risk Level")

    if confidence > 80:
        st.error("🔴 High Risk")
    elif confidence > 50:
        st.warning("🟠 Medium Risk")
    else:
        st.success("🟢 Low Risk")

    # ---------------- CONFIDENCE ----------------
    st.subheader("📈 Confidence Score")

    st.progress(confidence / 100)
    st.write(
        f"### {confidence}% Confidence"
    )

    # ---------------- KEYWORDS ----------------
    found_keywords = [
        word for word in spam_keywords
        if word.lower()
        in email_input.lower()
    ]

    st.subheader(
        "🔑 Suspicious Keywords"
    )

    if found_keywords:
        st.write(found_keywords)

        st.warning(
            "This email contains "
            "spam-related words."
        )
    else:
        st.success(
            "No suspicious keywords found."
        )

    # ---------------- SAVE HISTORY ----------------
    st.session_state.history.append({
        "Email": email_input[:50],
        "Result": result,
        "Confidence":
        f"{confidence}%"
    })

# ---------------- HISTORY ----------------
if st.session_state.history:

    st.subheader(
        "📜 Email Analysis History"
    )

    df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    # ---------------- CHART ----------------
    st.subheader(
        "📊 Spam vs Safe Emails"
    )

    chart_data = pd.DataFrame({
        "Category":
        ["Spam", "Safe"],
        "Count":
        [spam_count, safe_count]
    })

    fig, ax = plt.subplots()

    ax.pie(
        chart_data["Count"],
        labels=chart_data["Category"],
        autopct="%1.1f%%"
    )

    st.pyplot(fig)