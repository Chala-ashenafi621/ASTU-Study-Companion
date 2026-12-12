"""Storm-inspired authentication UI component: Login, Register, Forgot Password, and Password Reset views."""

from __future__ import annotations

import streamlit as st

from auth.service import AuthService, User
from components.styles import apply_auth_storm_styles
from utils.error_utils import StudyCompanionError

_VALID_AUTH_VIEWS = {"login", "register", "forgot", "reset"}

_LEFT_SHOWCASE_HTML = """
<div class="storm-hero-panel">
    <div class="storm-brand-row">
        <div class="storm-brand-emblem" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M13.2 2.5L5.5 13.1H11.4L10.3 21.5L18.5 10.6H12.5L13.2 2.5Z"
                      fill="white" stroke="rgba(255,255,255,0.65)" stroke-width="0.9"
                      stroke-linejoin="round"/>
            </svg>
        </div>
        <div class="storm-brand-meta">
            <span class="storm-brand-name">ASTU AI Assistant</span>
            <span class="storm-brand-tag">Academic Intelligence Workspace</span>
        </div>
    </div>
    <h1 class="storm-headline">
        Your Intelligence.<br>
        Your Knowledge.<br>
        <span class="storm-headline-accent">Your AI.</span>
    </h1>
    <p class="storm-supporting">
        A smarter way to explore, understand, and learn.
    </p>
    <div class="storm-horizon-rule" aria-hidden="true"></div>
    <div class="storm-feature-list">
        <div class="storm-feature-item">
            <span class="storm-feature-dot" aria-hidden="true"></span>
            <div>
                <div class="storm-feature-title">Private Study Knowledge Base</div>
                <div class="storm-feature-desc">Organize course materials, slides, and notes inside your isolated workspace.</div>
            </div>
        </div>
        <div class="storm-feature-item">
            <span class="storm-feature-dot" aria-hidden="true"></span>
            <div>
                <div class="storm-feature-title">Citation-Grounded Reasoning</div>
                <div class="storm-feature-desc">Trace answers back to exact pages, slides, and excerpts from your documents.</div>
            </div>
        </div>
        <div class="storm-feature-item">
            <span class="storm-feature-dot" aria-hidden="true"></span>
            <div>
                <div class="storm-feature-title">Focused Learning Companion</div>
                <div class="storm-feature-desc">Summarize concepts, synthesize study plans, and test mastery with interactive quizzes.</div>
            </div>
        </div>
    </div>
</div>
"""


def _set_auth_view(view: str) -> None:
    st.session_state["auth_view"] = view if view in _VALID_AUTH_VIEWS else "login"
    if view != "reset":
        st.session_state.pop("auth_reset_success", None)
    if view == "login":
        st.session_state.pop("auth_reset_notice", None)


def _render_card_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="auth-card-header">'
        f'<div class="auth-card-eyebrow">{eyebrow}</div>'
        f'<h2 class="auth-card-title">{title}</h2>'
        f'<p class="auth-card-subtitle">{subtitle}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_login_view(auth_service: AuthService) -> None:
    _render_card_header(
        eyebrow="Secure Sign In",
        title="Welcome Back",
        subtitle="Continue your conversation with ASTU AI Assistant.",
    )

    with st.form("login_form", clear_on_submit=False, border=False):
        email = st.text_input(
            "Email address",
            placeholder="student@astu.edu.et",
            autocomplete="email",
            key="login_email",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            autocomplete="current-password",
            key="login_password",
        )
        remember_me = st.checkbox(
            "Remember me",
            value=False,
            key="login_remember_me",
            help="Keep this session active for 7 days instead of 24 hours.",
        )
        submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
        if submitted:
            try:
                with st.spinner("Signing in to ASTU AI Assistant..."):
                    user, session_token = auth_service.login_user(
                        email=email,
                        password=password,
                        remember_me=remember_me,
                    )
                st.session_state["auth_session_token"] = session_token
                st.session_state["auth_login_welcome"] = user.name
                st.session_state.pop("active_conversation_id", None)
                st.session_state.pop("last_upload_notices", None)
                st.session_state.pop("auth_view", None)
                st.session_state.pop("auth_reset_notice", None)
                st.session_state.pop("auth_reset_success", None)
                st.success(f"Welcome back, {user.name}!")
                st.rerun()
            except StudyCompanionError as exc:
                st.error(str(exc))

    st.markdown('<div class="auth-divider-line" aria-hidden="true"></div>', unsafe_allow_html=True)
    col_forgot, col_register = st.columns(2)
    with col_forgot:
        if st.button("Forgot password?", type="tertiary", key="goto_forgot_btn", use_container_width=True):
            _set_auth_view("forgot")
            st.rerun()
    with col_register:
        if st.button("Create an account", type="tertiary", key="goto_register_btn", use_container_width=True):
            _set_auth_view("register")
            st.rerun()

    st.markdown(
        '<div class="auth-security-note">Protected by bcrypt password hashing &amp; isolated user workspaces</div>',
        unsafe_allow_html=True,
    )


def _render_register_view(auth_service: AuthService) -> None:
    _render_card_header(
        eyebrow="New Workspace",
        title="Create Account",
        subtitle="Set up your private ASTU AI Assistant account and knowledge base.",
    )

    with st.form("register_form", clear_on_submit=False, border=False):
        name = st.text_input(
            "Full name",
            placeholder="Abebe Bikila",
            autocomplete="name",
            key="reg_name",
        )
        email = st.text_input(
            "Email address",
            placeholder="student@astu.edu.et",
            autocomplete="email",
            key="reg_email",
        )
        department = st.text_input(
            "Department / Program (optional)",
            placeholder="e.g., Software Engineering",
            key="reg_dept",
        )
        password = st.text_input(
            "Password (min 8 chars, include letters & numbers)",
            type="password",
            placeholder="Create a strong password",
            autocomplete="new-password",
            key="reg_password",
        )
        confirm_pw = st.text_input(
            "Confirm password",
            type="password",
            placeholder="Re-enter your password",
            autocomplete="new-password",
            key="reg_confirm",
        )
        submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)
        if submitted:
            if password != confirm_pw:
                st.error("Passwords do not match.")
            else:
                try:
                    with st.spinner("Creating your account and isolated workspace..."):
                        user = auth_service.register_user(
                            name=name,
                            email=email,
                            password=password,
                            department=department,
                        )
                        _, session_token = auth_service.login_user(email=user.email, password=password)
                    st.session_state["auth_session_token"] = session_token
                    st.session_state["auth_login_welcome"] = user.name
                    st.session_state.pop("active_conversation_id", None)
                    st.session_state.pop("last_upload_notices", None)
                    st.session_state.pop("auth_view", None)
                    st.success("Account created! Opening ASTU AI Assistant...")
                    st.rerun()
                except StudyCompanionError as exc:
                    st.error(str(exc))

    st.markdown('<div class="auth-divider-line" aria-hidden="true"></div>', unsafe_allow_html=True)
    if st.button("Already have an account? Sign In", type="tertiary", key="goto_login_from_reg_btn", use_container_width=True):
        _set_auth_view("login")
        st.rerun()


def _render_forgot_password_view(auth_service: AuthService) -> None:
    _render_card_header(
        eyebrow="Account Recovery",
        title="Forgot Password",
        subtitle="Request a single-use password reset code sent via SMTP or local mail outbox.",
    )

    with st.form("reset_request_form", clear_on_submit=False, border=False):
        reset_email = st.text_input(
            "Account email",
            placeholder="student@astu.edu.et",
            autocomplete="email",
            key="reset_req_email",
        )
        req_submitted = st.form_submit_button("Request Reset Code", type="primary", use_container_width=True)
        if req_submitted:
            try:
                with st.spinner("Sending password reset instructions..."):
                    outcome = auth_service.request_password_reset(reset_email)
                st.session_state["auth_reset_notice"] = outcome.message
            except StudyCompanionError as exc:
                st.error(str(exc))

    notice = st.session_state.get("auth_reset_notice")
    if notice:
        st.info(notice)
        if st.button("Enter Reset Code →", type="secondary", key="goto_reset_after_req_btn", use_container_width=True):
            _set_auth_view("reset")
            st.rerun()

    st.markdown('<div class="auth-divider-line" aria-hidden="true"></div>', unsafe_allow_html=True)
    col_code, col_back = st.columns(2)
    with col_code:
        if st.button("Already have a reset code?", type="tertiary", key="goto_reset_from_forgot_btn", use_container_width=True):
            _set_auth_view("reset")
            st.rerun()
    with col_back:
        if st.button("← Back to Sign In", type="tertiary", key="goto_login_from_forgot_btn", use_container_width=True):
            _set_auth_view("login")
            st.rerun()


def _render_reset_password_view(auth_service: AuthService) -> None:
    _render_card_header(
        eyebrow="Complete Recovery",
        title="Reset Password",
        subtitle="Enter your single-use reset token and choose a new password.",
    )

    notice = st.session_state.get("auth_reset_notice")
    if notice:
        st.info(notice)

    with st.form("reset_confirm_form", clear_on_submit=True, border=False):
        reset_token = st.text_input(
            "Reset token / code",
            placeholder="Paste your reset token",
            autocomplete="one-time-code",
            key="reset_token_input",
        )
        new_pw = st.text_input(
            "New password",
            type="password",
            placeholder="Min 8 chars, letters & numbers",
            autocomplete="new-password",
            key="reset_new_pw",
        )
        confirm_new_pw = st.text_input(
            "Confirm new password",
            type="password",
            placeholder="Re-enter your new password",
            autocomplete="new-password",
            key="reset_confirm_pw",
        )
        confirm_submitted = st.form_submit_button("Set New Password", type="primary", use_container_width=True)
        if confirm_submitted:
            if new_pw != confirm_new_pw:
                st.error("New passwords do not match.")
            else:
                try:
                    with st.spinner("Updating password and securing sessions..."):
                        auth_service.confirm_password_reset(reset_token=reset_token, new_password=new_pw)
                    st.session_state.pop("auth_reset_notice", None)
                    st.session_state["auth_reset_success"] = True
                except StudyCompanionError as exc:
                    st.error(str(exc))

    if st.session_state.get("auth_reset_success"):
        st.success("Password updated! You can now sign in with your new password.")
        if st.button("Continue to Sign In", type="secondary", key="goto_login_after_reset_btn", use_container_width=True):
            _set_auth_view("login")
            st.rerun()

    st.markdown('<div class="auth-divider-line" aria-hidden="true"></div>', unsafe_allow_html=True)
    col_req, col_back = st.columns(2)
    with col_req:
        if st.button("Request reset code", type="tertiary", key="goto_forgot_from_reset_btn", use_container_width=True):
            _set_auth_view("forgot")
            st.rerun()
    with col_back:
        if st.button("← Back to Sign In", type="tertiary", key="goto_login_from_reset_btn", use_container_width=True):
            _set_auth_view("login")
            st.rerun()


def render_auth_gate(auth_service: AuthService) -> User | None:
    """
    Validate active session or render the storm-inspired Login / Register / Recovery views.

    Returns the authenticated User, or None while unauthenticated.
    """
    session_expired = False
    token = st.session_state.get("auth_session_token")
    if token:
        user = auth_service.authenticate_session(token)
        if user is not None:
            return user
        st.session_state.pop("auth_session_token", None)
        st.session_state.pop("active_conversation_id", None)
        session_expired = True

    apply_auth_storm_styles()

    auth_view = st.session_state.get("auth_view", "login")
    if auth_view not in _VALID_AUTH_VIEWS:
        auth_view = "login"
        st.session_state["auth_view"] = auth_view

    left_col, right_col = st.columns([1.15, 0.95], gap="large")

    with left_col:
        st.markdown(_LEFT_SHOWCASE_HTML, unsafe_allow_html=True)

    with right_col:
        with st.container(key="auth_glass_card"):
            if session_expired:
                st.warning("Your session has expired or was signed out. Please sign in again.")

            if auth_view == "register":
                _render_register_view(auth_service)
            elif auth_view == "forgot":
                _render_forgot_password_view(auth_service)
            elif auth_view == "reset":
                _render_reset_password_view(auth_service)
            else:
                _render_login_view(auth_service)

    return None
