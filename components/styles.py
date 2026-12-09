"""Minimalist, ChatGPT/Gemini-inspired adaptive CSS and brand identity components."""

from __future__ import annotations

import streamlit as st

BASE_CUSTOM_CSS = """
<style>
    @keyframes astuFadeIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Clean, spacious centered conversation column */
    .block-container {
        max-width: 880px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        animation: astuFadeIn 0.22s ease-out;
    }

    /* Keep Streamlit's top header unobtrusive while preserving sidebar collapse/expand controls */
    header[data-testid="stHeader"] {
        background: transparent !important;
        backdrop-filter: blur(8px);
    }

    /* Typography polish */
    html, body, [class*="css"] {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    /* Sidebar brand lockup */
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.25rem 0.15rem 0.65rem 0.15rem;
    }
    .brand-mark {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(135deg, #2563eb 0%, #4f46e5 55%, #0ea5e9 100%);
        box-shadow: 0 2px 10px rgba(37, 99, 235, 0.22);
        flex-shrink: 0;
    }
    .brand-text-wrap {
        display: flex;
        flex-direction: column;
        line-height: 1.15;
    }
    .brand-title {
        font-size: 1.02rem;
        font-weight: 700;
        letter-spacing: -0.015em;
    }
    .brand-subtitle {
        font-size: 0.74rem;
        opacity: 0.68;
        margin-top: 0.12rem;
    }

    /* Centered welcome experience */
    .welcome-wrap {
        text-align: center;
        padding: 2.6rem 1rem 1.4rem 1rem;
        animation: astuFadeIn 0.28s ease-out;
    }
    .welcome-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        border: 1px solid rgba(99, 102, 241, 0.28);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.09), rgba(79, 70, 229, 0.07));
        margin-bottom: 1rem;
    }
    .welcome-heading {
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        margin: 0 auto 0.65rem auto;
        max-width: 640px;
    }
    .welcome-sub {
        font-size: 0.96rem;
        opacity: 0.76;
        line-height: 1.55;
        max-width: 560px;
        margin: 0 auto 0.4rem auto;
    }

    /* Active chat context header bar */
    .chat-context-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        padding: 0.45rem 0.85rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.18);
        background-color: var(--secondary-background-color);
        margin-bottom: 0.85rem;
        font-size: 0.84rem;
    }
    .chat-context-title {
        font-weight: 600;
        opacity: 0.92;
    }
    .chat-context-meta {
        font-size: 0.78rem;
        opacity: 0.72;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        padding: 0.95rem 1.05rem;
        border-radius: 16px;
        margin-bottom: 0.55rem;
        border: 1px solid rgba(128, 128, 128, 0.12);
        animation: astuFadeIn 0.18s ease-out;
        transition: border-color 0.18s ease;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: rgba(128, 128, 128, 0.24);
    }

    /* Refined buttons and inputs */
    .stButton > button {
        border-radius: 10px;
        font-weight: 500;
        transition: transform 0.12s ease, border-color 0.16s ease, background-color 0.16s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
    }
    [data-testid="stChatInput"] {
        border-radius: 16px;
    }

    /* Status & metadata pills */
    .mode-pill {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.24);
        background-color: var(--secondary-background-color);
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .tool-pill {
        display: inline-block;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 500;
        border: 1px solid rgba(16, 185, 129, 0.34);
        background-color: rgba(16, 185, 129, 0.08);
        margin-right: 0.32rem;
        margin-bottom: 0.35rem;
    }
    .attach-pill {
        display: inline-block;
        padding: 0.18rem 0.58rem;
        border-radius: 8px;
        font-size: 0.78rem;
        border: 1px solid rgba(37, 99, 235, 0.3);
        background-color: rgba(37, 99, 235, 0.08);
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }

    /* Source cards */
    .source-card {
        padding: 0.7rem 0.95rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        background-color: var(--secondary-background-color);
        margin-bottom: 0.45rem;
        line-height: 1.55;
    }
    .source-meta {
        font-weight: 600;
        font-size: 0.88rem;
    }

    /* Auth header */
    .auth-hero {
        text-align: center;
        padding: 1.5rem 0.5rem 0.75rem 0.5rem;
    }
    .auth-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0.55rem 0 0.25rem 0;
    }
    .auth-sub {
        font-size: 0.92rem;
        opacity: 0.76;
        margin: 0;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.85rem;
            padding-right: 0.85rem;
            padding-top: 1rem;
        }
        .welcome-heading {
            font-size: 1.55rem;
        }
        .welcome-wrap {
            padding: 1.4rem 0.4rem 0.9rem 0.4rem;
        }
    }
</style>
"""

LIGHT_THEME_OVERRIDE_CSS = """
<style>
    :root {
        --background-color: #ffffff;
        --secondary-background-color: #f4f6f9;
        --text-color: #0f172a;
    }
    .stApp {
        background-color: #ffffff;
        color: #0f172a;
    }
    [data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
</style>
"""

DARK_THEME_OVERRIDE_CSS = """
<style>
    :root {
        --background-color: #0f1117;
        --secondary-background-color: #181b23;
        --text-color: #e5e7eb;
    }
    .stApp {
        background-color: #0f1117;
        color: #e5e7eb;
    }
    [data-testid="stSidebar"] {
        background-color: #14171f;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
</style>
"""


def apply_custom_styles(theme_mode: str = "auto") -> None:
    """Inject responsive, accessible ChatGPT/Gemini-inspired CSS with optional light/dark overrides."""
    st.markdown(BASE_CUSTOM_CSS, unsafe_allow_html=True)
    mode = (theme_mode or "auto").strip().lower()
    if mode == "light":
        st.markdown(LIGHT_THEME_OVERRIDE_CSS, unsafe_allow_html=True)
    elif mode == "dark":
        st.markdown(DARK_THEME_OVERRIDE_CSS, unsafe_allow_html=True)


def render_header() -> None:
    """Render a minimal brand header when explicitly requested (preserved for compatibility)."""
    st.markdown(
        '<div class="brand-lockup" aria-label="ASTU AI Assistant">'
        '<div class="brand-mark">✦</div>'
        '<div class="brand-text-wrap">'
        '<span class="brand-title">ASTU AI Assistant</span>'
        '<span class="brand-subtitle">Powered by Gemini, LlamaIndex &amp; ChromaDB</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )
