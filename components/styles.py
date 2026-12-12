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


AUTH_STORM_CSS = """
<style>
    @keyframes stormCloudDriftA {
        0% { transform: translate3d(-3%, -2%, 0) scale(1); }
        50% { transform: translate3d(3%, 2.5%, 0) scale(1.06); }
        100% { transform: translate3d(-1.5%, 4%, 0) scale(1.02); }
    }

    @keyframes stormCloudDriftB {
        0% { transform: translate3d(2%, 3%, 0) scale(1.04); }
        50% { transform: translate3d(-3%, -2%, 0) scale(0.98); }
        100% { transform: translate3d(3.5%, -3%, 0) scale(1.05); }
    }

    @keyframes stormFlashAmbient {
        0%, 66%, 100% { opacity: 0.04; }
        69% { opacity: 0.24; }
        71% { opacity: 0.08; }
        74% { opacity: 0.30; }
        80% { opacity: 0.05; }
    }

    @keyframes stormVeinPulse {
        0%, 66%, 100% { opacity: 0.06; }
        69% { opacity: 0.42; }
        71% { opacity: 0.14; }
        74% { opacity: 0.56; }
        81% { opacity: 0.06; }
    }

    @keyframes authCardEnter {
        from { opacity: 0; transform: translate3d(0, 16px, 0) scale(0.985); }
        to { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
    }

    @keyframes heroFadeUp {
        from { opacity: 0; transform: translate3d(0, 12px, 0); }
        to { opacity: 1; transform: translate3d(0, 0, 0); }
    }

    /* Full-bleed midnight storm canvas for unauthenticated views */
    html, body {
        overflow-x: hidden !important;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: #030612 !important;
        color: #f1f5f9 !important;
        overflow-x: hidden !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        backdrop-filter: none !important;
    }
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }

    /* Centered split-screen viewport */
    [data-testid="stMainBlockContainer"],
    .block-container {
        position: relative;
        z-index: 2;
        max-width: 1180px !important;
        min-height: 100vh;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 2.2rem 2rem 2.5rem 2rem !important;
        animation: none !important;
    }

    /* Fixed atmospheric storm backdrop */
    .storm-backdrop {
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        overflow: hidden;
        background:
            radial-gradient(ellipse 95% 70% at 18% 12%, rgba(29, 78, 216, 0.22), transparent 58%),
            radial-gradient(ellipse 85% 65% at 86% 18%, rgba(124, 58, 237, 0.20), transparent 56%),
            radial-gradient(ellipse 90% 60% at 50% 95%, rgba(14, 165, 233, 0.10), transparent 62%),
            linear-gradient(160deg, #020510 0%, #060c1f 48%, #090e24 100%);
    }
    .storm-cloud-1 {
        position: absolute;
        inset: -18%;
        background:
            radial-gradient(ellipse 46% 36% at 24% 28%, rgba(56, 189, 248, 0.16) 0%, rgba(37, 99, 235, 0.08) 42%, transparent 72%),
            radial-gradient(ellipse 42% 32% at 72% 68%, rgba(99, 102, 241, 0.15) 0%, transparent 70%);
        filter: blur(42px);
        animation: stormCloudDriftA 28s ease-in-out infinite alternate;
        will-change: transform;
    }
    .storm-cloud-2 {
        position: absolute;
        inset: -16%;
        background:
            radial-gradient(ellipse 44% 34% at 78% 24%, rgba(139, 92, 246, 0.18) 0%, rgba(79, 70, 229, 0.08) 45%, transparent 72%),
            radial-gradient(ellipse 38% 28% at 18% 78%, rgba(37, 99, 235, 0.14) 0%, transparent 70%);
        filter: blur(50px);
        animation: stormCloudDriftB 36s ease-in-out infinite alternate;
        will-change: transform;
    }
    .storm-lightning-glow {
        position: absolute;
        inset: -10%;
        background:
            radial-gradient(circle at 26% 24%, rgba(125, 211, 252, 0.34) 0%, rgba(59, 130, 246, 0.14) 26%, transparent 56%),
            radial-gradient(circle at 68% 18%, rgba(167, 139, 250, 0.20) 0%, transparent 48%);
        mix-blend-mode: screen;
        animation: stormFlashAmbient 11s ease-in-out infinite;
        will-change: opacity;
    }
    .storm-lightning-svg {
        position: absolute;
        top: -2%;
        left: 6%;
        width: 440px;
        max-width: 48vw;
        height: auto;
        opacity: 0.12;
        filter: drop-shadow(0 0 14px rgba(56, 189, 248, 0.55)) drop-shadow(0 0 28px rgba(139, 92, 246, 0.35));
        animation: stormVeinPulse 11s ease-in-out infinite;
        will-change: opacity;
    }
    .storm-grid-overlay {
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(rgba(148, 163, 184, 0.055) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
        background-size: 56px 56px;
        mask-image: radial-gradient(ellipse 75% 65% at 50% 45%, #000 20%, transparent 80%);
        -webkit-mask-image: radial-gradient(ellipse 75% 65% at 50% 45%, #000 20%, transparent 80%);
        opacity: 0.45;
    }

    /* Vertically align the split-screen columns */
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"],
    [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 3rem !important;
    }
    .st-key-auth_glass_card [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 0.5rem !important;
    }

    /* Left Showcase Panel */
    .storm-hero-panel {
        padding: 1rem 1.25rem 1rem 0.25rem;
        animation: heroFadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .storm-brand-row {
        display: inline-flex;
        align-items: center;
        gap: 0.85rem;
        margin-bottom: 2rem;
        padding: 0.48rem 0.95rem 0.48rem 0.55rem;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.20);
        background: rgba(15, 23, 42, 0.55);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: 0 8px 24px -8px rgba(2, 6, 23, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .storm-brand-emblem {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #2563eb 0%, #4f46e5 52%, #7c3aed 100%);
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.42), inset 0 1px 1px rgba(255, 255, 255, 0.35);
        flex-shrink: 0;
    }
    .storm-brand-meta {
        display: flex;
        flex-direction: column;
        line-height: 1.15;
    }
    .storm-brand-name {
        font-size: 0.94rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        color: #f8fafc;
    }
    .storm-brand-tag {
        font-size: 0.72rem;
        color: #94a3b8;
        letter-spacing: 0.03em;
        margin-top: 0.12rem;
    }
    .storm-headline {
        font-size: clamp(2.15rem, 3.8vw, 3.25rem);
        font-weight: 800;
        line-height: 1.09;
        letter-spacing: -0.035em;
        color: #f8fafc;
        margin: 0 0 1.15rem 0;
    }
    .storm-headline-accent {
        background: linear-gradient(110deg, #7dd3fc 0%, #38bdf8 34%, #818cf8 68%, #c084fc 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .storm-supporting {
        font-size: 1.08rem;
        line-height: 1.6;
        color: #cbd5e1;
        max-width: 470px;
        margin: 0 0 1.85rem 0;
    }
    .storm-horizon-rule {
        height: 1px;
        width: 100%;
        max-width: 420px;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.65) 0%, rgba(139, 92, 246, 0.45) 48%, transparent 100%);
        margin-bottom: 1.65rem;
    }
    .storm-feature-list {
        display: grid;
        gap: 0.85rem;
        max-width: 460px;
    }
    .storm-feature-item {
        display: flex;
        align-items: flex-start;
        gap: 0.85rem;
        padding: 0.85rem 1rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.56), rgba(9, 14, 34, 0.42));
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        transition: border-color 0.25s ease, transform 0.25s ease;
    }
    .storm-feature-item:hover {
        border-color: rgba(56, 189, 248, 0.34);
        transform: translateX(3px);
    }
    .storm-feature-dot {
        width: 9px;
        height: 9px;
        border-radius: 999px;
        margin-top: 0.36rem;
        flex-shrink: 0;
        background: linear-gradient(135deg, #38bdf8, #8b5cf6);
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.75);
    }
    .storm-feature-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 0.14rem;
    }
    .storm-feature-desc {
        font-size: 0.81rem;
        line-height: 1.45;
        color: #94a3b8;
    }

    /* Right Glassmorphism Auth Card */
    .st-key-auth_glass_card {
        background: linear-gradient(155deg, rgba(15, 23, 42, 0.76) 0%, rgba(10, 16, 36, 0.88) 100%) !important;
        backdrop-filter: blur(22px) saturate(140%);
        -webkit-backdrop-filter: blur(22px) saturate(140%);
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-top: 1px solid rgba(56, 189, 248, 0.40) !important;
        border-radius: 22px !important;
        padding: 2.15rem 2rem 1.8rem 2rem !important;
        box-shadow:
            0 28px 65px -16px rgba(2, 6, 23, 0.88),
            0 0 42px -12px rgba(59, 130, 246, 0.25),
            inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
        animation: authCardEnter 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .auth-card-header {
        margin-bottom: 1.25rem;
    }
    .auth-card-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin-bottom: 0.5rem;
    }
    .auth-card-title {
        font-size: 1.72rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .auth-card-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        line-height: 1.5;
        margin: 0;
    }
    .auth-divider-line {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.22), transparent);
        margin: 0.85rem 0 0.65rem 0;
    }
    .auth-security-note {
        text-align: center;
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.85rem;
    }

    /* Form & Input styling inside glass card */
    .st-key-auth_glass_card [data-testid="stForm"] {
        border: none !important;
        padding: 0 !important;
        background: transparent !important;
    }
    .st-key-auth_glass_card [data-testid="stWidgetLabel"] p,
    .st-key-auth_glass_card label {
        color: #cbd5e1 !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }
    .st-key-auth_glass_card [data-testid="stTextInput"] div[data-baseweb="input"],
    .st-key-auth_glass_card [data-testid="stTextInput"] div[data-baseweb="base-input"] {
        background-color: rgba(7, 11, 26, 0.82) !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 12px !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
    }
    .st-key-auth_glass_card [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
    .st-key-auth_glass_card [data-testid="stTextInput"] div[data-baseweb="base-input"]:focus-within {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18), 0 0 20px rgba(139, 92, 246, 0.18) !important;
        background-color: rgba(10, 16, 38, 0.96) !important;
    }
    .st-key-auth_glass_card [data-testid="stTextInput"] input {
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
        caret-color: #38bdf8 !important;
        font-size: 0.94rem !important;
    }
    .st-key-auth_glass_card [data-testid="stTextInput"] input::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
    }
    /* Show/hide password toggle inside st.text_input */
    .st-key-auth_glass_card [data-testid="stTextInput"] button {
        color: #94a3b8 !important;
        background: transparent !important;
        border: none !important;
        transition: color 0.16s ease;
    }
    .st-key-auth_glass_card [data-testid="stTextInput"] button:hover {
        color: #7dd3fc !important;
        transform: none !important;
    }

    /* Checkbox styling */
    .st-key-auth_glass_card [data-testid="stCheckbox"] label span {
        color: #cbd5e1 !important;
        font-size: 0.85rem !important;
    }

    /* Primary Submit & Action Buttons */
    .st-key-auth_glass_card [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"],
    .st-key-auth_glass_card button[kind="primary"],
    .st-key-auth_glass_card button[data-testid="stBaseButton-primaryFormSubmit"],
    .st-key-auth_glass_card button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #4f46e5 52%, #7c3aed 100%) !important;
        border: 1px solid rgba(147, 197, 253, 0.35) !important;
        color: #ffffff !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        min-height: 2.85rem !important;
        box-shadow: 0 10px 26px -6px rgba(37, 99, 235, 0.55), 0 0 18px rgba(124, 58, 237, 0.25) !important;
        transition: transform 0.18s ease, box-shadow 0.22s ease, filter 0.22s ease !important;
    }
    .st-key-auth_glass_card [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover,
    .st-key-auth_glass_card button[kind="primary"]:hover,
    .st-key-auth_glass_card button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
    .st-key-auth_glass_card button[data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-1px) !important;
        filter: brightness(1.08);
        box-shadow: 0 14px 34px -6px rgba(56, 189, 248, 0.50), 0 0 26px rgba(139, 92, 246, 0.42) !important;
    }
    .st-key-auth_glass_card [data-testid="stFormSubmitButton"] button:focus-visible,
    .st-key-auth_glass_card button:focus-visible {
        outline: 2px solid #38bdf8 !important;
        outline-offset: 2px !important;
    }

    /* Secondary buttons */
    .st-key-auth_glass_card button[kind="secondary"],
    .st-key-auth_glass_card button[data-testid="stBaseButton-secondary"] {
        background: rgba(30, 41, 59, 0.62) !important;
        border: 1px solid rgba(148, 163, 184, 0.26) !important;
        color: #e2e8f0 !important;
        border-radius: 11px !important;
    }
    .st-key-auth_glass_card button[kind="secondary"]:hover,
    .st-key-auth_glass_card button[data-testid="stBaseButton-secondary"]:hover {
        border-color: rgba(56, 189, 248, 0.5) !important;
        color: #ffffff !important;
    }

    /* Tertiary link-style buttons */
    .st-key-auth_glass_card button[kind="tertiary"],
    .st-key-auth_glass_card button[data-testid="stBaseButton-tertiary"] {
        background: transparent !important;
        border: none !important;
        color: #7dd3fc !important;
        padding: 0.2rem 0.25rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        min-height: auto !important;
        box-shadow: none !important;
    }
    .st-key-auth_glass_card button[kind="tertiary"]:hover,
    .st-key-auth_glass_card button[data-testid="stBaseButton-tertiary"]:hover {
        color: #bae6fd !important;
        text-decoration: underline !important;
        transform: none !important;
    }

    /* Accessible dark-glass alert banners */
    .st-key-auth_glass_card [data-testid="stAlert"] {
        border-radius: 12px !important;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: #f8fafc !important;
    }
    .st-key-auth_glass_card [data-testid="stAlert"] p {
        color: #f1f5f9 !important;
    }
    .st-key-auth_glass_card [data-testid="stSpinner"] {
        color: #bae6fd !important;
    }

    /* Tablet & Mobile Responsive */
    @media (max-width: 900px) {
        [data-testid="stMainBlockContainer"],
        .block-container {
            min-height: auto;
            justify-content: flex-start;
            padding: 1.4rem 1.15rem 2.2rem 1.15rem !important;
        }
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"],
        [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
            gap: 1.5rem !important;
        }
        .storm-hero-panel {
            padding: 0.25rem 0 0 0;
        }
        .storm-brand-row {
            margin-bottom: 1.15rem;
        }
        .storm-headline {
            font-size: 2rem;
            margin-bottom: 0.65rem;
        }
        .storm-supporting {
            font-size: 0.96rem;
            margin-bottom: 1rem;
        }
        .storm-horizon-rule {
            margin-bottom: 0.85rem;
        }
        .st-key-auth_glass_card {
            padding: 1.6rem 1.35rem 1.45rem 1.35rem !important;
            border-radius: 18px !important;
        }
    }

    @media (max-width: 640px) {
        .storm-cloud-2,
        .storm-lightning-svg,
        .storm-grid-overlay,
        .storm-feature-list {
            display: none !important;
        }
        .storm-cloud-1 {
            filter: blur(28px);
        }
        .storm-headline {
            font-size: 1.72rem;
        }
        .auth-card-title {
            font-size: 1.45rem;
        }
    }

    /* Respect reduced-motion accessibility preferences */
    @media (prefers-reduced-motion: reduce) {
        .storm-cloud-1,
        .storm-cloud-2,
        .storm-lightning-glow,
        .storm-lightning-svg,
        .storm-hero-panel,
        .st-key-auth_glass_card {
            animation: none !important;
            transition: none !important;
        }
        .storm-feature-item,
        .st-key-auth_glass_card button {
            transition: none !important;
        }
    }
</style>
"""


def apply_auth_storm_styles() -> None:
    """Inject the storm-inspired dark glassmorphism styles and atmospheric backdrop."""
    st.markdown(AUTH_STORM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="storm-backdrop" aria-hidden="true">'
        '  <div class="storm-cloud-1"></div>'
        '  <div class="storm-cloud-2"></div>'
        '  <div class="storm-lightning-glow"></div>'
        '  <svg class="storm-lightning-svg" viewBox="0 0 360 360" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '    <path d="M178 10L142 108L186 122L128 242L152 250L116 332" stroke="url(#stormBoltGrad)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        '    <path d="M164 114L224 166L208 176L252 232" stroke="url(#stormBoltGrad)" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round" opacity="0.65"/>'
        '    <defs>'
        '      <linearGradient id="stormBoltGrad" x1="178" y1="10" x2="120" y2="332" gradientUnits="userSpaceOnUse">'
        '        <stop offset="0%" stop-color="#bae6fd" stop-opacity="0.9"/>'
        '        <stop offset="52%" stop-color="#38bdf8" stop-opacity="0.65"/>'
        '        <stop offset="100%" stop-color="#8b5cf6" stop-opacity="0"/>'
        '      </linearGradient>'
        '    </defs>'
        '  </svg>'
        '  <div class="storm-grid-overlay"></div>'
        '</div>',
        unsafe_allow_html=True,
    )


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
