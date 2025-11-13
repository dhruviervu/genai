"""Streamlit UI for the Fact Verifier."""

from __future__ import annotations

import json
import os
import random
import sys
import time
import streamlit as st

# Ensure project root is on sys.path when run from arbitrary CWD
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fact_verifier.app.api import run_verification

# Page configuration
st.set_page_config(
    page_title="Fact Verifier",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    .claim-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        border-left: 4px solid #3b82f6;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: transform 0.2s;
    }
    .claim-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        font-weight: 600;
        font-size: 0.875rem;
        margin-top: 0.5rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    .evidence-box {
        background-color: #ffffff;
        padding: 1.25rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
        border: 2px solid #e5e7eb;
        color: #1f2937 !important;
        font-size: 0.95rem;
        line-height: 1.7;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    .evidence-box mark {
        background-color: #fef08a !important;
        color: #854d0e !important;
        padding: 0.15rem 0.3rem;
        border-radius: 0.25rem;
        font-weight: 600;
    }
    .evidence-box p, .evidence-box div {
        color: #1f2937 !important;
    }
    .score-badge {
        display: inline-block;
        padding: 0.4rem 0.9rem;
        background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%);
        color: #3730a3;
        border-radius: 0.375rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-top: 0.5rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
    }
    .stTextArea > div > div > textarea {
        font-size: 1rem;
        line-height: 1.6;
        border-radius: 0.5rem;
    }
    .loading-container {
        text-align: center;
        padding: 2rem;
    }
    .loading-emoji {
        font-size: 3rem;
        animation: bounce 1s infinite;
    }
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    .stButton > button {
        border-radius: 0.5rem;
        font-weight: 600;
        padding: 0.75rem 2rem;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🔍 AI Output Fact Verifier</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Verify factual claims using Wikipedia evidence</p>', unsafe_allow_html=True)

# Input section
st.markdown("### 📝 Enter Text to Verify")
user_text = st.text_area(
    "Enter text to verify",
    height=200,
    placeholder="Enter the text containing factual claims you want to verify. For example: 'Barack Obama was the 44th President of the United States.'",
    label_visibility="collapsed"
)

# Verify button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    verify_button = st.button("🔍 Verify Claims", type="primary", use_container_width=True)

if verify_button:
    if not user_text or not user_text.strip():
        st.warning("⚠️ Please enter some text to verify.")
    else:
        # Loading animation with emoji
        loading_emojis = ["🔍", "📚", "🔎", "📖", "🔬", "💡", "⚡", "🚀"]
        loading_emoji = random.choice(loading_emojis)
        
        # Show loading message
        loading_msg = st.empty()
        loading_msg.markdown(
            f"""
            <div class="loading-container">
                <div class="loading-emoji">{loading_emoji}</div>
                <p style="margin-top: 1rem; color: #6b7280; font-size: 1.1rem; font-weight: 500;">
                    Verifying facts... This may take a moment
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Run verification
        try:
            results = run_verification(user_text)
        except Exception as e:
            loading_msg.empty()
            st.error(f"❌ Error during verification: {str(e)}")
            results = None
        
        loading_msg.empty()
        
        if not results:
            st.info("ℹ️ No claims detected or no evidence found. Try entering text with factual statements.")
        else:
            st.markdown(f"### 📊 Results ({len(results)} claim{'s' if len(results) > 1 else ''} found)")
            st.divider()
            
            for idx, r in enumerate(results, 1):
                verdict = r.get("verdict", "Not Enough Evidence")
                
                # Color scheme
                color_map = {
                    "Supported": {"bg": "#d1fae5", "text": "#065f46", "border": "#10b981"},
                    "Refuted": {"bg": "#fee2e2", "text": "#991b1b", "border": "#ef4444"},
                    "Not Enough Evidence": {"bg": "#fef3c7", "text": "#92400e", "border": "#f59e0b"},
                }
                colors = color_map.get(verdict, {"bg": "#f3f4f6", "text": "#374151", "border": "#6b7280"})
                
                # Claim card
                with st.container():
                    st.markdown(f'<div class="claim-card" style="border-left-color: {colors["border"]};">', unsafe_allow_html=True)
                    
                    # Claim text
                    st.markdown(f"**Claim {idx}:** {r['text']}")
                    
                    # Verdict badge
                    st.markdown(
                        f'<div class="verdict-badge" style="background-color: {colors["bg"]}; color: {colors["text"]};">'
                        f'Verdict: {verdict}</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Scores
                    final_score = r.get('final_score', 0.0)
                    confidence = r.get('confidence', 0.0)
                    st.markdown(
                        f'<div style="margin-top: 0.75rem;">'
                        f'<span class="score-badge">Final Score: {final_score:.2f}</span>'
                        f'<span class="score-badge">Confidence: {confidence:.2f}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Evidence
                    if r.get("highlighted_evidence") or r.get("best_evidence_text"):
                        st.markdown("**📚 Best Evidence:**")
                        evidence_text = r.get("highlighted_evidence") or r.get("best_evidence_text", "")
                        st.markdown(
                            f'<div class="evidence-box">{evidence_text}</div>',
                            unsafe_allow_html=True
                        )
                    
                    # Explanation
                    if r.get("explanation"):
                        with st.expander("💡 Explanation"):
                            st.write(r["explanation"])
                    
                    # Full JSON trace
                    with st.expander("🔧 Technical Details (JSON)"):
                        st.code(json.dumps(r, indent=2), language="json")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.divider()

# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #6b7280; font-size: 0.875rem;">'
    'Powered by Wikipedia • Evidence-based fact verification'
    '</p>',
    unsafe_allow_html=True
)


