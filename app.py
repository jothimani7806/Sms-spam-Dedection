import streamlit as st
import pickle
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ----------------------------------------------------
# 1. Page Configurations & Branding
# ----------------------------------------------------
st.set_page_config(
    page_title="SentinSMS | Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Elegant CSS Styling
st.markdown("""
    <style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .spam-box {
        background-color: #FEF2F2;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #FCA5A5;
        border-left: 6px solid #EF4444;
        color: #991B1B;
        margin-top: 1rem;
    }
    .ham-box {
        background-color: #F0FDF4;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #BBF7D0;
        border-left: 6px solid #22C55E;
        color: #166534;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 2. Model & Vectorizer Lazy-Loading Logic
# ----------------------------------------------------
@st.cache_resource
def load_classifier_pipeline():
    """
    Attempts to load the pre-trained vectorizer and model.
    Falls back gracefully by training on a basic corpus if files are missing.
    """
    model_path = "spam_model.pkl"
    vectorizer_path = "vectorizer.pkl"
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        with open(model_path, "rb") as m_file:
            model = pickle.load(m_file)
        with open(vectorizer_path, "rb") as v_file:
            tfidf = pickle.load(v_file)
        return tfidf, model, "Loaded production models successfully."
    else:
        # Fallback dataset matching the exact strategy from the notebook
        fallback_data = {
            'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam'],
            'message': [
                "Hey, are we still meeting up for dinner tonight?",
                "WINNER! As a valued network customer you have been selected to receive a £900 prize reward!",
                "Just finished my assignment, going to sleep now. See you tomorrow.",
                "URGENT! Your mobile number has won a £2,000 bonus prize. Call 09061701461 box4322.",
                "Can you please pick up some milk on your way back home?",
                "FREE entry into our weekly competition to win an iPad! Text standard rates apply.",
                "Rofl. Its true to its name. Let me know when you arrive.",
                "PRIVATE! Your account statement shows outstanding points. Call now to claim."
            ]
        }
        df_mock = pd.DataFrame(fallback_data)
        X = df_mock['message']
        y = df_mock['label']
        
        tfidf = TfidfVectorizer(stop_words='english')
        X_tfidf = tfidf.fit_transform(X)
        
        model = MultinomialNB()
        model.fit(X_tfidf, y)
        return tfidf, model, "Running on localized fallback environment (Saved assets not found)."

# Load assets
tfidf, model, status_msg = load_classifier_pipeline()

# ----------------------------------------------------
# 3. Sidebar Configuration
# ----------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/747/747305.png", width=70)
    st.markdown("### **SentinSMS Control Panel**")
    st.write("An enterprise-grade NLP tool utilizing a Naive Bayes classifier pipeline to inspect SMS payloads.")
    st.markdown("---")
    
    st.markdown("🔍 **System Pipeline Metrics**")
    st.caption(f"**Status:** {status_msg}")
    st.caption("**Classifier Engine:** Multinomial Naive Bayes")
    st.caption("**Feature Extractor:** TF-IDF Vectorizer")
    
    st.markdown("---")
    st.markdown("💡 **Sample Test Cases**")
    st.write("Copy an example to test your system:")
    st.code("Claim your free gift card now! Text WIN to 55555.")
    st.code("Hey, are we still meeting up for dinner tonight?")

# ----------------------------------------------------
# 4. Main UI Layout
# ----------------------------------------------------
st.markdown('<div class="main-title">🛡️ SentinSMS AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Real-time intelligent SMS classification & security screening platform.</div>', unsafe_allow_html=True)

# Everything grouped inside a clean, modern frame
with st.container(border=True):
    st.markdown("### 🔍 Analyze Message Payloads")
    st.caption("Paste any text payload below to parse features and calculate security risks.")
    
    sms_input = st.text_area(
        label="SMS Text Body",
        placeholder="Type here or paste suspicious messaging contents...",
        height=140,
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_btn = st.button("Run Analytics", type="primary", use_container_width=True)
    with col2:
        if st.button("Clear Input", type="secondary"):
            st.rerun()

# ----------------------------------------------------
# 5. Prediction Engine Processing
# ----------------------------------------------------
if analyze_btn:
    if not sms_input.strip():
        st.sidebar.error("⚠️ Please provide text before running analytics.")
    else:
        with st.spinner("Processing text tokens and verifying vectors..."):
            # Transform text sample to fit pipeline vectors
            vectorized_sms = tfidf.transform([sms_input])
            
            # Predict label string directly ('spam' or 'ham')
            prediction = model.predict(vectorized_sms)[0]
            
            # Extract probability array safely
            probabilities = model.predict_proba(vectorized_sms)[0]
            classes = list(model.classes_)
            
            # Match indices to determine accurate percentages
            spam_index = classes.index('spam') if 'spam' in classes else 1
            ham_index = classes.index('ham') if 'ham' in classes else 0
            
            spam_prob = probabilities[spam_index] * 100
            ham_prob = probabilities[ham_index] * 100
            
            # Display results underneath the analytics panel
            st.markdown("---")
            st.markdown("### Analytics Report")
            
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric(label="Legitimate Score (Ham)", value=f"{ham_prob:.2f}%")
            with metric_col2:
                st.metric(label="Spam Threshold Score", value=f"{spam_prob:.2f}%")
            
            # Check string labels explicitly instead of numeric 1 or 0
            if str(prediction).lower() == 'spam':
                st.markdown(f"""
                <div class="spam-box">
                    <h4>⚠️ WARNING: HIGH RISK PAYLOAD DETECTED</h4>
                    <p>This message has been classified as <strong>SPAM / FRAUDULENT</strong> with a confidence scoring parameter of <strong>{spam_prob:.1f}%</strong>.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="ham-box">
                    <h4>✅ SECURE LOG: HAM / LEGITIMATE</h4>
                    <p>The processing engine classifies this message text as <strong>LEGITIMATE (HAM)</strong> with a metric score of <strong>{ham_prob:.1f}%</strong> confidence.</p>
                </div>
                """, unsafe_allow_html=True)