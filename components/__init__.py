"""Streamlit UI components for ASTU Study Companion."""

from components.account import render_account_page
from components.admin import render_admin_page
from components.auth import render_auth_gate
from components.chat import render_chat_interface, render_sources_expander
from components.dashboard import render_dashboard_page
from components.learning import render_learning_hub_page
from components.materials import render_materials_page
from components.sidebar import SidebarState, render_sidebar
from components.study_tools import render_study_tools_page
from components.styles import apply_custom_styles, render_header

__all__ = [
    "SidebarState",
    "apply_custom_styles",
    "render_account_page",
    "render_admin_page",
    "render_auth_gate",
    "render_chat_interface",
    "render_dashboard_page",
    "render_header",
    "render_learning_hub_page",
    "render_materials_page",
    "render_sidebar",
    "render_sources_expander",
    "render_study_tools_page",
]
