"""Sidebar navigation, user session controls, conversation search/organization, and assistant mode controls."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from auth.service import AuthService, User
from config.prompts import ANSWER_STYLES, DEFAULT_ANSWER_STYLE
from services.materials import STATUS_INDEXED, MaterialService
from services.qa import QAService, group_conversations_by_date
from utils.cache_utils import get_user_data_version
from utils.error_utils import StudyCompanionError


@st.cache_data(ttl=60, show_spinner=False)
def _cached_sidebar_summary(
    _materials: MaterialService,
    user_id: str,
    data_version: int,
) -> dict[str, object]:
    """Return pickle-safe primitive sidebar counts and selectors keyed by user and version."""
    docs = _materials.list_documents(user_id)
    courses = _materials.list_courses(user_id)
    chunk_count = int(_materials.get_user_chunk_count(user_id))
    return {
        "total_docs": len(docs),
        "indexed_docs": [
            {"id": str(d.id), "original_filename": str(d.original_filename)}
            for d in docs
            if d.status == STATUS_INDEXED
        ],
        "courses": [
            {"id": str(c.id), "name": str(c.name)}
            for c in courses
        ],
        "chunk_count": chunk_count,
    }


@dataclass(frozen=True)
class SidebarState:
    """User selections returned from the sidebar for the active page and assistant query."""

    active_page: str
    active_conversation_id: str | None
    top_k: int
    answer_style: str
    assistant_mode: str
    course_id: str | None
    document_ids: list[str] | None
    compare_documents: bool
    stream_responses: bool = True


def render_sidebar(
    user: User,
    auth_service: AuthService,
    materials: MaterialService,
    qa_service: QAService,
    default_top_k: int,
) -> SidebarState:
    """Render authenticated user sidebar controls and return active view + assistant options."""
    with st.sidebar:
        role_tag = " · Admin" if user.role == "admin" else ""
        st.markdown(f"**{user.name}**{role_tag}")
        st.caption(user.email + (f" · {user.department}" if user.department else ""))
        if st.button("Sign Out", use_container_width=True):
            auth_service.logout_session(st.session_state.get("auth_session_token"))
            st.query_params.pop("chat", None)
            for key in (
                "auth_session_token",
                "active_conversation_id",
                "new_chat_mode",
                "last_upload_notices",
                "inspected_citation",
                "preview_doc_id",
                "edit_doc_id",
                "confirm_delete_conv_id",
                "staged_chat_files",
                "editing_msg_id",
                "copy_msg_id",
            ):
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        pages = [
            "Study Chat",
            "Dashboard",
            "Study Materials",
            "Study Tools",
            "Bookmarks & Progress",
            "Account & Profile",
        ]
        if user.role == "admin":
            pages.append("Admin Panel")

        default_page = st.session_state.get("nav_page", "Study Chat")
        page_idx = pages.index(default_page) if default_page in pages else 0
        active_page = st.radio("Workspace", options=pages, index=page_idx, key="nav_page_radio")
        st.session_state["nav_page"] = active_page

        summary = _cached_sidebar_summary(
            materials, user.id, get_user_data_version(user.id)
        )
        total_docs = int(summary["total_docs"])
        indexed_docs = list(summary["indexed_docs"])
        courses = list(summary["courses"])
        chunk_count = int(summary["chunk_count"])

        if indexed_docs:
            st.success(f"{len(indexed_docs)}/{total_docs} indexed · {chunk_count} chunks")
        elif total_docs:
            st.warning(f"{total_docs} file(s) uploaded, 0 indexed yet.")
        else:
            st.info("Ready for General AI chat, or upload files for grounded study Q&A.")

        st.divider()
        st.subheader("Conversations")
        if st.button("+ New Chat", type="primary", use_container_width=True):
            st.session_state["active_conversation_id"] = None
            st.session_state["new_chat_mode"] = True
            st.session_state["nav_page"] = "Study Chat"
            st.query_params.pop("chat", None)
            for k in ("inspected_citation", "editing_msg_id", "copy_msg_id", "confirm_delete_conv_id", "show_rename_conv"):
                st.session_state.pop(k, None)
            st.rerun()

        search_q = st.text_input("Search conversations", placeholder="Search title or messages...", key="conv_search_q")
        show_archived = st.checkbox("Include archived", value=False, key="conv_show_archived")

        try:
            search_hits = qa_service.search_conversations(user.id, search_q, include_archived=show_archived)
        except StudyCompanionError as exc:
            st.error(f"Could not load conversations: {exc}")
            search_hits = []

        page_size_conv = 20
        total_convs = len(search_hits)
        if total_convs > page_size_conv:
            total_conv_pages = (total_convs + page_size_conv - 1) // page_size_conv
            conv_page = st.number_input(
                f"Conversation page (1-{total_conv_pages})",
                min_value=1,
                max_value=total_conv_pages,
                value=1,
                step=1,
                key="sidebar_conv_page",
            )
            start_c = (int(conv_page) - 1) * page_size_conv
            paged_hits = search_hits[start_c : start_c + page_size_conv]
        else:
            paged_hits = search_hits
        conversations = [h.conversation for h in paged_hits]
        hit_snippets = {h.conversation.id: h.matched_snippet for h in paged_hits if h.matched_snippet}

        active_conv_id: str | None = st.session_state.get("active_conversation_id")
        is_draft_new_chat = bool(st.session_state.get("new_chat_mode", False))
        conv_ids = [c.id for c in conversations]

        if not is_draft_new_chat:
            if active_conv_id is None:
                qp_chat = st.query_params.get("chat")
                if isinstance(qp_chat, str) and qp_chat:
                    try:
                        restored = qa_service.get_conversation(user.id, qp_chat)
                        active_conv_id = restored.id
                    except StudyCompanionError:
                        st.query_params.pop("chat", None)
                        active_conv_id = None
            if active_conv_id not in conv_ids:
                # Preserve explicit archived selection if still owned by user; otherwise pick latest
                if active_conv_id:
                    try:
                        qa_service.get_conversation(user.id, active_conv_id)
                    except StudyCompanionError:
                        active_conv_id = conv_ids[0] if conv_ids else None
                else:
                    active_conv_id = conv_ids[0] if conv_ids else None
            st.session_state["active_conversation_id"] = active_conv_id
        else:
            active_conv_id = None
            st.session_state["active_conversation_id"] = None

        with st.expander("New Chat Options", expanded=False):
            with st.form("new_conv_form", clear_on_submit=True):
                new_conv_title = st.text_input("Custom title (optional)", placeholder="e.g., Graph Theory Review")
                course_opts = [""] + [c["id"] for c in courses]
                course_names = {c["id"]: c["name"] for c in courses}
                new_conv_course = st.selectbox(
                    "Course (optional)",
                    options=course_opts,
                    format_func=lambda cid: "General" if not cid else course_names[cid],
                )
                new_conv_mode = st.selectbox(
                    "Default mode",
                    options=["auto", "general", "study_materials"],
                    format_func=lambda m: {
                        "auto": "Auto (Smart)",
                        "general": "General AI",
                        "study_materials": "Study Materials Only",
                    }[m],
                )
                if st.form_submit_button("Create Custom Chat", use_container_width=True):
                    created = qa_service.create_conversation(
                        user.id,
                        title=new_conv_title.strip() or "New Chat",
                        course_id=new_conv_course or None,
                        default_mode=new_conv_mode,
                    )
                    st.session_state["active_conversation_id"] = created.id
                    st.session_state["new_chat_mode"] = False
                    st.session_state["nav_page"] = "Study Chat"
                    st.query_params["chat"] = created.id
                    st.session_state.pop("inspected_citation", None)
                    st.rerun()

        if conversations:
            conv_map = {c.id: c for c in conversations}
            grouped_convs = group_conversations_by_date(conversations)
            for group_label, group_items in grouped_convs:
                st.caption(f"**{group_label}**")
                for conv in group_items:
                    is_selected = conv.id == active_conv_id
                    prefix = "📦 " if conv.is_archived else ("▸ " if is_selected else "💬 ")
                    display_title = f"{prefix}{conv.title}"
                    if len(display_title) > 36:
                        display_title = display_title[:33] + "..."
                    if st.button(
                        display_title,
                        key=f"conv_item_{conv.id}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                        help=conv.title,
                    ):
                        st.session_state["active_conversation_id"] = conv.id
                        st.session_state["new_chat_mode"] = False
                        st.session_state["nav_page"] = "Study Chat"
                        st.query_params["chat"] = conv.id
                        for k in ("inspected_citation", "confirm_delete_conv_id", "editing_msg_id", "show_rename_conv"):
                            st.session_state.pop(k, None)
                        st.rerun()
                    if conv.id in hit_snippets and search_q.strip():
                        st.caption(f"_{hit_snippets[conv.id]}_")

            if active_conv_id and active_conv_id in conv_map:
                selected_conv = active_conv_id
                col_ren, col_arch, col_del = st.columns(3)
                with col_ren:
                    if st.button("Rename", key="ren_conv_btn", use_container_width=True):
                        st.session_state["show_rename_conv"] = not st.session_state.get("show_rename_conv", False)
                with col_arch:
                    is_arch = conv_map[selected_conv].is_archived
                    if st.button("Unarchive" if is_arch else "Archive", key="arch_conv_btn", use_container_width=True):
                        qa_service.archive_conversation(user.id, selected_conv, archived=not is_arch)
                        st.rerun()
                with col_del:
                    if st.button("Delete", key="del_conv_btn", use_container_width=True):
                        st.session_state["confirm_delete_conv_id"] = selected_conv

                if st.session_state.get("confirm_delete_conv_id") == selected_conv:
                    st.warning(f"Permanently delete '{conv_map[selected_conv].title}'?")
                    c_yes, c_no = st.columns(2)
                    if c_yes.button("Confirm Delete", key="confirm_del_conv_yes", type="primary", use_container_width=True):
                        qa_service.delete_conversation(user.id, selected_conv)
                        st.session_state["active_conversation_id"] = None
                        st.session_state["new_chat_mode"] = False
                        st.query_params.pop("chat", None)
                        st.session_state.pop("confirm_delete_conv_id", None)
                        st.session_state.pop("inspected_citation", None)
                        st.rerun()
                    if c_no.button("Cancel", key="confirm_del_conv_no", use_container_width=True):
                        st.session_state.pop("confirm_delete_conv_id", None)
                        st.rerun()

                if st.session_state.get("show_rename_conv"):
                    with st.form("rename_conv_form"):
                        new_title = st.text_input("Conversation title", value=conv_map[selected_conv].title)
                        if st.form_submit_button("Save Title", use_container_width=True):
                            try:
                                qa_service.rename_conversation(user.id, selected_conv, new_title)
                                st.session_state["show_rename_conv"] = False
                                st.rerun()
                            except StudyCompanionError as exc:
                                st.error(str(exc))
        elif search_q.strip():
            st.caption("No conversations matched your search.")
        else:
            st.caption("No saved conversations yet. Send a message to start one.")

        st.divider()
        st.subheader("Assistant Mode & Scope")
        assistant_mode = st.radio(
            "Assistant mode",
            options=["auto", "general", "study_materials"],
            format_func=lambda m: {
                "auto": "Auto (Study + General)",
                "general": "General AI Chat",
                "study_materials": "Study Materials Only",
            }[m],
            key="qa_assistant_mode",
        )

        selected_course_id: str | None = None
        selected_doc_ids: list[str] | None = None
        compare_documents = False
        if assistant_mode != "general":
            scope_mode = st.radio(
                "Knowledge source",
                options=["All my materials", "By course", "Selected document(s)"],
                key="qa_scope_mode",
            )
            if scope_mode == "By course":
                if courses:
                    course_map = {c["id"]: c["name"] for c in courses}
                    selected_course_id = st.selectbox(
                        "Course",
                        options=[c["id"] for c in courses],
                        format_func=lambda cid: course_map[cid],
                        key="qa_scope_course",
                    )
                else:
                    st.caption("No courses created yet.")
            elif scope_mode == "Selected document(s)":
                if indexed_docs:
                    doc_map = {d["id"]: d["original_filename"] for d in indexed_docs}
                    picked = st.multiselect(
                        "Choose document(s)",
                        options=list(doc_map.keys()),
                        default=list(doc_map.keys())[:2],
                        format_func=lambda did: doc_map[did],
                        key="qa_scope_docs",
                    )
                    selected_doc_ids = picked
                else:
                    st.caption("No indexed documents available yet.")

            compare_documents = st.checkbox(
                "Compare concepts across multiple documents",
                value=bool(selected_doc_ids and len(selected_doc_ids) >= 2),
                help="Balances retrieval across multiple documents and compares similarities/differences.",
                key="qa_compare_docs",
            )

        style_keys = list(ANSWER_STYLES.keys())
        pref = user.preferred_answer_style if user.preferred_answer_style in style_keys else DEFAULT_ANSWER_STYLE
        answer_style = st.selectbox(
            "Answer style",
            options=style_keys,
            index=style_keys.index(pref),
            format_func=lambda k: ANSWER_STYLES[k][0],
            key="qa_answer_style",
        )

        top_k = st.slider(
            "Retrieved chunks (top_k)",
            min_value=1,
            max_value=10,
            value=min(max(default_top_k, 1), 10),
            help="Controls how many top-matching document chunks are retrieved in study-material mode.",
        )

        stream_responses = st.checkbox(
            "Stream response tokens",
            value=True,
            help="Stream live tokens from Gemini (uncheck to use instant response caching for repeated queries).",
        )

        st.caption(
            f"Provider: `Gemini` | Model: `{materials.config.llm_model}`"
        )

    return SidebarState(
        active_page=active_page,
        active_conversation_id=active_conv_id,
        top_k=top_k,
        answer_style=answer_style,
        assistant_mode=assistant_mode,
        course_id=selected_course_id,
        document_ids=selected_doc_ids,
        compare_documents=compare_documents,
        stream_responses=stream_responses,
    )
