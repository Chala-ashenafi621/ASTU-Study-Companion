"""
ASTU Study Companion — Single Main Entry Point (Streamlit Monolith).

Run locally with:
    streamlit run app.py
Or deploy directly to Streamlit Community Cloud pointing to app.py.
"""

from __future__ import annotations

import logging
import os

import streamlit as st

import config
import rag.models
from auth import AuthService
from components import (
    apply_custom_styles,
    render_account_page,
    render_admin_page,
    render_auth_gate,
    render_chat_interface,
    render_dashboard_page,
    render_header,
    render_learning_hub_page,
    render_materials_page,
    render_sidebar,
    render_study_tools_page,
)
from services import LearningService, MaterialService, QAService, StudyToolsService
from storage import Database
from utils.error_utils import StudyCompanionError, redact_api_key
from utils.logging_utils import APP_LOGGER_NAME, setup_logging

logger = logging.getLogger(f"{APP_LOGGER_NAME}.app")

st.set_page_config(
    page_title="ASTU Study Companion",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing ASTU Study Companion...")
def get_services() -> tuple[AuthService, MaterialService, QAService, StudyToolsService, LearningService]:
    """Initialize settings, SQLite database, Gemini models, and application services."""
    settings = config.load_settings()
    setup_logging(settings.log_level)
    rag.models.configure_models(settings)
    db = Database(settings.resolved_db_path())
    auth_service = AuthService(db=db, config=settings)
    materials = MaterialService(db=db, config=settings, configure_models_on_init=False)
    qa_service = QAService(db=db, config=settings, materials=materials, auth=auth_service)
    study_tools = StudyToolsService(db=db, config=settings, auth=auth_service, materials=materials)
    learning = LearningService(db=db, materials=materials, qa=qa_service)
    return auth_service, materials, qa_service, study_tools, learning


def main() -> None:
    apply_custom_styles()
    render_header()

    try:
        auth_service, materials, qa_service, study_tools, learning = get_services()
    except StudyCompanionError as exc:
        st.error(f"Configuration Error: {exc}")
        st.info(
            "For local runs, copy `.env.example` to `.env` in the project root and set `GOOGLE_API_KEY`. "
            "On Streamlit Community Cloud, add `GOOGLE_API_KEY` in App Settings → Secrets."
        )
        if st.button("Retry Setup", help="Re-check .env and environment variables."):
            st.cache_resource.clear()
            st.rerun()
        return
    except Exception as exc:
        setup_logging(os.getenv("LOG_LEVEL", "INFO"))
        logger.exception("Unhandled startup failure while initializing ASTU Study Companion.")
        safe_detail = redact_api_key(str(exc), os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        st.error(
            f"Startup Error ({type(exc).__name__}): {safe_detail}. "
            "Check the application logs for full details."
        )
        if st.button("Retry Setup", help="Clear cached resources and retry initialization."):
            st.cache_resource.clear()
            st.rerun()
        return

    user = render_auth_gate(auth_service)
    if user is None:
        return

    sidebar_state = render_sidebar(
        user=user,
        auth_service=auth_service,
        materials=materials,
        qa_service=qa_service,
        default_top_k=materials.config.similarity_top_k,
    )

    if sidebar_state.active_page == "Dashboard":
        render_dashboard_page(user=user, learning=learning)
    elif sidebar_state.active_page == "Study Materials":
        render_materials_page(user=user, materials=materials)
    elif sidebar_state.active_page == "Study Tools":
        render_study_tools_page(user=user, materials=materials, tools=study_tools, learning=learning)
    elif sidebar_state.active_page == "Bookmarks & Progress":
        render_learning_hub_page(user=user, materials=materials, learning=learning)
    elif sidebar_state.active_page == "Account & Profile":
        render_account_page(user=user, auth_service=auth_service, materials=materials)
    elif sidebar_state.active_page == "Admin Panel":
        render_admin_page(user=user, auth_service=auth_service)
    else:
        render_chat_interface(
            user=user,
            qa_service=qa_service,
            materials=materials,
            learning=learning,
            conversation_id=sidebar_state.active_conversation_id,
            top_k=sidebar_state.top_k,
            answer_style=sidebar_state.answer_style,
            assistant_mode=sidebar_state.assistant_mode,
            course_id=sidebar_state.course_id,
            document_ids=sidebar_state.document_ids,
            compare_documents=sidebar_state.compare_documents,
            stream_responses=sidebar_state.stream_responses,
        )


if __name__ == "__main__":
    main()
