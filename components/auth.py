"""Authentication UI component: Login, Register, and Password Reset views for ASTU AI Assistant."""

from __future__ import annotations

import streamlit as st

from auth.service import AuthService, User
from utils.error_utils import StudyCompanionError


def render_auth_gate(auth_service: AuthService) -> User | None:
    """
    Validate active session or render Login / Register / Reset Password forms.

    Returns the authenticated User, or None while unauthenticated.
    """
    token = st.session_state.get("auth_session_token")
    if token:
        user = auth_service.authenticate_session(token)
        if user is not None:
            return user
        st.session_state.pop("auth_session_token", None)
        st.session_state.pop("active_conversation_id", None)
        st.warning("Your session has expired or was signed out. Please sign in again.")

    _, center_col, _ = st.columns([0.6, 1.8, 0.6])
    with center_col:
        st.markdown(
            '<div class="auth-hero">'
            '<div class="brand-mark" style="margin:0 auto;width:44px;height:44px;font-size:1.3rem;">✦</div>'
            '<h1 class="auth-title">ASTU AI Assistant</h1>'
            '<p class="auth-sub">Sign in to start chatting with Gemini and your private knowledge base.</p>'
            "</div>",
            unsafe_allow_html=True,
        )

        tab_login, tab_register, tab_reset = st.tabs(["Sign In", "Create Account", "Reset Password"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email address", placeholder="student@astu.edu.et", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    try:
                        user, session_token = auth_service.login_user(email=email, password=password)
                        st.session_state["auth_session_token"] = session_token
                        st.session_state.pop("active_conversation_id", None)
                        st.session_state.pop("last_upload_notices", None)
                        st.success(f"Welcome back, {user.name}!")
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

        with tab_register:
            with st.form("register_form", clear_on_submit=False):
                name = st.text_input("Full name", placeholder="Abebe Bikila", key="reg_name")
                email = st.text_input("Email address", placeholder="student@astu.edu.et", key="reg_email")
                department = st.text_input(
                    "Department / Program (optional)",
                    placeholder="e.g., Software Engineering",
                    key="reg_dept",
                )
                password = st.text_input(
                    "Password (min 8 chars, include letters & numbers)",
                    type="password",
                    key="reg_password",
                )
                confirm_pw = st.text_input("Confirm password", type="password", key="reg_confirm")
                submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if submitted:
                    if password != confirm_pw:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            user = auth_service.register_user(
                                name=name,
                                email=email,
                                password=password,
                                department=department,
                            )
                            _, session_token = auth_service.login_user(email=user.email, password=password)
                            st.session_state["auth_session_token"] = session_token
                            st.success("Account created! Opening ASTU AI Assistant...")
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))

        with tab_reset:
            st.caption(
                "Request a single-use password reset code. If SMTP email is configured it is emailed; "
                "in local setups it is written to the restricted local mail outbox."
            )
            with st.form("reset_request_form", clear_on_submit=False):
                reset_email = st.text_input("Account email", placeholder="student@astu.edu.et", key="reset_req_email")
                req_submitted = st.form_submit_button("Request Reset Code", use_container_width=True)
                if req_submitted:
                    try:
                        outcome = auth_service.request_password_reset(reset_email)
                        st.info(outcome.message)
                    except StudyCompanionError as exc:
                        st.error(str(exc))

            st.divider()
            with st.form("reset_confirm_form", clear_on_submit=True):
                reset_token = st.text_input("Reset token / code", key="reset_token_input")
                new_pw = st.text_input("New password", type="password", key="reset_new_pw")
                confirm_new_pw = st.text_input("Confirm new password", type="password", key="reset_confirm_pw")
                confirm_submitted = st.form_submit_button("Set New Password", type="primary", use_container_width=True)
                if confirm_submitted:
                    if new_pw != confirm_new_pw:
                        st.error("New passwords do not match.")
                    else:
                        try:
                            auth_service.confirm_password_reset(reset_token=reset_token, new_password=new_pw)
                            st.success("Password updated! You can now sign in with your new password.")
                        except StudyCompanionError as exc:
                            st.error(str(exc))

    return None
