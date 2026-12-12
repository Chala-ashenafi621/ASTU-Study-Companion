"""Streamlit UI components for ASTU AI Assistant."""

from components.account import render_account_page
from components.admin import render_admin_page
from components.auth import render_auth_gate
from components.chat import render_chat_interface, render_sources_expander
from components.materials import render_materials_page
from components.sidebar import SidebarState, render_sidebar
from components.styles import apply_auth_storm_styles, apply_custom_styles, render_header

__all__ = [
    "SidebarState",
    "apply_auth_storm_styles",
    "apply_custom_styles",
    "render_account_page",
    "render_admin_page",
    "render_auth_gate",
    "render_chat_interface",
    "render_header",
    "render_materials_page",
    "render_sidebar",
    "render_sources_expander",
]
