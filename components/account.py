"""Account profile, password change, usage quotas, and permanent account deletion views."""

from __future__ import annotations

import streamlit as st

from auth.service import AuthService, User
from config.prompts import ANSWER_STYLES
from rag.models import get_token_usage_stats
from services.materials import STATUS_FAILED, STATUS_INDEXED, MaterialService
from utils.error_utils import StudyCompanionError
from utils.file_utils import format_file_size


def render_account_page(
    user: User,
    auth_service: AuthService,
    materials: MaterialService,
) -> User:
    """Render Settings, Appearance, profile editing, password change, quota usage, and account deletion."""
    h_l, h_r = st.columns([4, 1.2])
    h_l.subheader("Settings & Account")
    if h_r.button("← Back to Chat", key="settings_back_to_chat", use_container_width=True):
        st.session_state["nav_page"] = "Chat"
        st.rerun()

    theme_options = ["auto", "light", "dark"]
    curr_theme = st.session_state.get("ui_theme_mode", "auto")
    theme_idx = theme_options.index(curr_theme) if curr_theme in theme_options else 0
    picked_theme = st.selectbox(
        "Appearance",
        options=theme_options,
        index=theme_idx,
        format_func=lambda m: {"auto": "Auto (System / Streamlit Theme)", "light": "Light", "dark": "Dark"}[m],
        key="settings_theme_select",
    )
    if picked_theme != curr_theme:
        st.session_state["ui_theme_mode"] = picked_theme
        st.rerun()

    docs = materials.list_documents(user.id)
    courses = materials.list_courses(user.id)
    total_size = sum(d.size_bytes for d in docs)
    indexed_count = sum(1 for d in docs if d.status == STATUS_INDEXED)
    failed_count = sum(1 for d in docs if d.status == STATUS_FAILED)
    chunk_count = materials.get_user_chunk_count(user.id)
    max_storage = materials.config.max_user_storage_bytes
    max_docs = materials.config.max_user_documents
    max_ai = materials.config.max_ai_calls_per_hour

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Courses", len(courses))
    c2.metric("Documents", f"{indexed_count}/{len(docs)} (max {max_docs})")
    c3.metric("Storage Used", f"{format_file_size(total_size)} / {format_file_size(max_storage)}")
    c4.metric("AI Requests (1h)", f"{user.ai_calls_used} / {max_ai}")
    if failed_count:
        st.warning(f"{failed_count} document(s) failed processing. Open Knowledge Base to inspect or reprocess.")
    st.caption(f"Vector chunks in isolated workspace: {chunk_count} | Account role: `{user.role}`")
    tok_stats = get_token_usage_stats()
    st.caption(
        f"Session AI telemetry — Calls: {tok_stats.total_calls} (Cache hits: {tok_stats.cache_hits}) · "
        f"Est. tokens: {tok_stats.prompt_tokens_est + tok_stats.completion_tokens_est:,} · "
        f"Est. cost: \\${tok_stats.estimated_cost_usd:.5f}"
    )

    col_profile, col_security = st.columns(2)

    with col_profile:
        st.markdown("#### Profile & Study Preferences")
        style_keys = list(ANSWER_STYLES.keys())
        default_idx = style_keys.index(user.preferred_answer_style) if user.preferred_answer_style in style_keys else 1
        with st.form("profile_update_form"):
            name = st.text_input("Full name", value=user.name)
            email = st.text_input("Email address", value=user.email)
            department = st.text_input("Department / Program", value=user.department)
            preferred_style = st.selectbox(
                "Default answer style",
                options=style_keys,
                index=default_idx,
                format_func=lambda k: ANSWER_STYLES[k][0],
            )
            save_profile = st.form_submit_button("Save Profile", type="primary", use_container_width=True)
            if save_profile:
                try:
                    updated = auth_service.update_profile(
                        user_id=user.id,
                        name=name,
                        email=email,
                        department=department,
                        preferred_answer_style=preferred_style,
                    )
                    st.success("Profile updated.")
                    return updated
                except StudyCompanionError as exc:
                    st.error(str(exc))

    with col_security:
        st.markdown("#### Change Password")
        with st.form("change_password_form", clear_on_submit=True):
            current_pw = st.text_input("Current password", type="password")
            new_pw = st.text_input("New password", type="password")
            confirm_pw = st.text_input("Confirm new password", type="password")
            submitted = st.form_submit_button("Update Password", use_container_width=True)
            if submitted:
                if new_pw != confirm_pw:
                    st.error("New passwords do not match.")
                else:
                    try:
                        fresh_token = auth_service.change_password(
                            user_id=user.id,
                            current_password=current_pw,
                            new_password=new_pw,
                        )
                        st.session_state["auth_session_token"] = fresh_token
                        st.success("Password updated and other sessions signed out.")
                    except StudyCompanionError as exc:
                        st.error(str(exc))

    st.divider()
    with st.expander("Danger Zone — Permanently Delete Account", expanded=False):
        st.warning(
            "Deleting your account permanently removes your profile, uploaded documents, vector index, "
            "conversations, study notes, summaries, quizzes, flashcards, bookmarks, and study plans. "
            "Only an anonymized deletion audit record is retained."
        )
        with st.form("delete_own_account_form", clear_on_submit=True):
            del_pw = st.text_input("Enter your current password to confirm", type="password")
            ack = st.checkbox("I understand this action permanently deletes all my workspace data.")
            if st.form_submit_button("Permanently Delete My Account"):
                if not ack:
                    st.error("Please confirm that you understand the data deletion policy.")
                else:
                    try:
                        auth_service.delete_own_account(user.id, del_pw)
                        st.session_state.clear()
                        st.success("Your account and private workspace data have been permanently deleted.")
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

    return user
