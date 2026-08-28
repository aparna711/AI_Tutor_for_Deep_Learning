import os
import re
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

def check_password():
    """
    Renders login screen and returns True if user is authenticated.
    Stores auth state in st.session_state["authenticated"].
    """
    def get_cred(key, default):
        if key in st.secrets:
            return st.secrets[key]
        val = os.getenv(key)
        if val and val not in ("your_api_key_here", "your_username_here"):
            return val
        return default

    username_expected = get_cred("TUTOR_USERNAME", "admin")
    password_expected = get_cred("TUTOR_PASSWORD", "tutorpassword123")

    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if st.session_state["authenticated"]:
        return True

    # ── Login page global styles ──────────────────────────────────────────────
    st.markdown("""
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@700;800&family=Inter:wght@400;500&display=swap" rel="stylesheet">
        <style>
        .stApp {
            background-color: #f0f4fb !important;
            background-image:
                radial-gradient(at 0% 0%,   rgba(30,136,229,0.10) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(99,102,241,0.07) 0px, transparent 50%) !important;
            color: #0f172a !important;
        }
        /* Force all text dark */
        .stApp *, .stApp p, .stApp label, .stApp span { color: #0f172a !important; }
        
        /* Authenticate button — blue background, white bold text */
        div.stFormSubmitButton > button {
            background-color: #1E88E5 !important;
            color: #ffffff !important;
            border: none !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            padding: 0.55rem 1rem !important;
            font-size: 15px !important;
        }
        div.stFormSubmitButton > button:hover {
            background-color: #1565C0 !important;
        }
        /* White text inside login inputs (dark background fields) */
        .stTextInput input {
            color: #ffffff !important;
            background-color: #1e293b !important;
            border: 1px solid rgba(255,255,255,0.2) !important;
            border-radius: 8px !important;
        }
        .stTextInput input::placeholder { color: rgba(255,255,255,0.45) !important; }
     
        </style>
    """, unsafe_allow_html=True)

    # ── Layout ────────────────────────────────────────────────────────────────
    _, col, _ = st.columns([1, 1.6, 1])
    with col:
        # App logo
        if os.path.exists("tutor_logo.jpg"):
            st.image("tutor_logo.jpg", width="stretch")
        else:
            st.markdown("<div style='text-align:center;font-size:4rem'>🎓</div>", unsafe_allow_html=True)

        st.markdown(
            "<h2 style='font-family:Outfit,sans-serif;font-weight:800;font-size:26px;"
            "background:linear-gradient(90deg,#1E88E5,#4F46E5);-webkit-background-clip:text;"
            "-webkit-text-fill-color:transparent;background-clip:text;text-align:center;"
            "margin-bottom:4px'>Deep Learning AI Tutor</h2>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='text-align:center;color:#475569;font-size:14px;margin-bottom:18px'>"
            "Enter your credentials to start your learning journey</p>",
            unsafe_allow_html=True
        )

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="e.g. admin")
            password = st.text_input("Password", type="password", placeholder="password")
            submit  = st.form_submit_button("Authenticate", use_container_width=True)

            if submit:
                if username == username_expected and password == password_expected:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials. Please try again.")

    return False


def logout():
    """Clears login state and forces rerun."""
    st.session_state["authenticated"] = False
    st.rerun()


