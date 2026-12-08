"""Responsive, theme-adaptive conversational AI CSS and application header component."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .block-container {
        max-width: 1180px;
        padding-top: 1.15rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        padding: 1.15rem 1.45rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.24);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
        letter-spacing: -0.01em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        margin: 0;
        line-height: 1.5;
        opacity: 0.9;
    }
    .mode-pill {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.28);
        background-color: var(--secondary-background-color);
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
    }
    .attach-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 8px;
        font-size: 0.8rem;
        border: 1px solid rgba(37, 99, 235, 0.32);
        background-color: rgba(37, 99, 235, 0.07);
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    .source-card {
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.24);
        background-color: var(--secondary-background-color);
        margin-bottom: 0.5rem;
        line-height: 1.55;
    }
    .source-meta {
        font-weight: 600;
        font-size: 0.9rem;
    }
    .flashcard-face {
        padding: 1.35rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(37, 99, 235, 0.3);
        background-color: var(--secondary-background-color);
        margin: 0.5rem 0 0.9rem 0;
        line-height: 1.6;
        transition: border-color 0.2s ease;
    }
    .flashcard-face:hover {
        border-color: rgba(37, 99, 235, 0.65);
    }
    .doc-item {
        padding: 0.5rem 0.7rem;
        border-radius: 8px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }
        .hero-title {
            font-size: 1.4rem;
        }
    }
</style>
"""


def apply_custom_styles() -> None:
    """Inject responsive, accessible CSS compatible with light and dark themes."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_header() -> None:
    """Render the ASTU Study Companion identity header."""
    st.markdown(
        '<section class="hero-card" aria-label="Application overview">'
        '<h1 class="hero-title">🎓 ASTU Study Companion</h1>'
        '<p class="hero-subtitle">'
        "Conversational AI assistant for university students — ask general questions, debug code, "
        "attach study files in chat, and get citation-grounded answers from your course materials."
        "</p>"
        "</section>",
        unsafe_allow_html=True,
    )
