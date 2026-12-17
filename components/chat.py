"""Modern ChatGPT/Gemini-inspired conversational AI interface for ASTU AI Assistant."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from auth.service import User
from config.prompts import ANSWER_STYLES
from rag.pipeline import QueryOptions
from services.learning import LearningService
from services.materials import STATUS_INDEXED, MaterialService
from services.qa import MessageRecord, QAService
from utils.error_utils import StudyCompanionError
from utils.export_utils import export_as_markdown, export_as_pdf

UPLOAD_EXTENSIONS = ["pdf", "docx", "txt", "md", "pptx", "csv", "xlsx"]

PROMPT_SUGGESTIONS: list[tuple[str, str, str]] = [
    ("Explain a CS Concept", "Explain Big-O time and space complexity with concrete Python code examples.", "general"),
    ("List My Documents", "What documents do I currently have uploaded and indexed in my knowledge base?", "auto"),
    ("Find & Summarize Notes", "Search my uploaded materials, summarize the main topic, and highlight key definitions.", "auto"),
    ("Summarize My Notes", "Summarize the key concepts and main takeaways from my uploaded materials.", "study_materials"),
    ("Quiz Me on Materials", "Create five practice questions from my uploaded notes with answers and explanations.", "study_materials"),
    ("Debug Python Code", "Explain why binary search fails when mid = (low + high) // 2 or bounds are off-by-one, and show clean code.", "general"),
]


def _format_location(page: str | None, file_type: str | None) -> str:
    if not page:
        return "Location N/A"
    if file_type == ".pptx":
        return f"Slide {page}"
    if file_type == ".xlsx" and page.startswith("Sheet:"):
        return page
    if file_type == ".pdf":
        return f"Page {page}"
    return f"Section {page}"


def _render_clickable_citations(
    user: User,
    msg_id: str,
    sources: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    materials: MaterialService,
) -> None:
    if not sources:
        return

    st.markdown("**Sources** *(click to inspect)*:")
    cols = st.columns(min(len(sources), 4))
    for idx, src in enumerate(sources):
        filename = src.get("filename", "Unknown file")
        loc = _format_location(src.get("page"), src.get("file_type"))
        label = f"[{idx + 1}] {filename} · {loc}"
        col = cols[idx % len(cols)]
        if col.button(label, key=f"cite_{msg_id}_{idx}", use_container_width=True):
            current = st.session_state.get("inspected_citation")
            target = (msg_id, idx)
            st.session_state["inspected_citation"] = None if current == target else target

    inspected = st.session_state.get("inspected_citation")
    if inspected and inspected[0] == msg_id:
        sel_idx = inspected[1]
        if 0 <= sel_idx < len(sources):
            src = sources[sel_idx]
            filename = src.get("filename", "Unknown file")
            page = src.get("page")
            doc_id = src.get("document_id")
            matching = [c for c in chunks if c.get("filename") == filename and c.get("page") == page]
            if not matching:
                matching = [c for c in chunks if c.get("filename") == filename]

            with st.container(border=True):
                st.markdown(
                    f"**Source Inspector:** `{filename}` · {_format_location(page, src.get('file_type'))}"
                    + (f" · Course: {src['course_name']}" if src.get("course_name") else "")
                )
                for chunk in matching:
                    score = chunk.get("score")
                    score_txt = f"Relevance: {score:.2f}" if isinstance(score, (int, float)) else ""
                    st.caption(f"Excerpt #{chunk.get('rank', '?')}" + (f" | {score_txt}" if score_txt else ""))
                    st.write(chunk.get("text") or "_No excerpt text available._")

                if doc_id:
                    try:
                        preview = materials.preview_document(user.id, doc_id, max_chars=2500)
                        with st.expander(f"Preview full document: {filename}", expanded=False):
                            st.text_area(
                                "Document excerpt",
                                value=preview.preview_text,
                                height=180,
                                disabled=True,
                                key=f"cite_prev_{msg_id}_{sel_idx}",
                            )
                    except StudyCompanionError:
                        pass


def _render_agent_activity_expander(meta: dict[str, Any]) -> None:
    """Render concise tool-execution details and action summary without exposing internal chain-of-thought."""
    tool_calls: list[dict[str, Any]] = meta.get("tool_calls") or []
    reasoning_summary: str = meta.get("reasoning_summary") or ""
    if not meta.get("agent_used") and not tool_calls and not reasoning_summary:
        return

    title = (
        f"🤖 AI Agent Activity ({len(tool_calls)} tool call(s))"
        if tool_calls
        else "🤖 AI Agent Activity (Direct Response)"
    )
    with st.expander(title, expanded=False):
        if reasoning_summary:
            st.markdown(f"**Summary:** {reasoning_summary}")
        if tool_calls:
            for idx, tc in enumerate(tool_calls, start=1):
                tname = tc.get("tool_name", "unknown")
                action_lbl = tc.get("action_label") or tname.replace("_", " ").title()
                status = tc.get("status", "ok")
                dur = tc.get("duration_ms")
                args = tc.get("arguments") or {}
                arg_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items() if v not in (None, ""))
                dur_str = f" · {dur:.0f} ms" if isinstance(dur, (int, float)) else ""
                st.markdown(f"**{idx}. {action_lbl}** (`{tname}({arg_str})`) — `{status}`{dur_str}")
                preview = tc.get("output_preview")
                if preview:
                    st.caption(preview)
        else:
            st.caption("Answered directly without external retrieval tools.")


def render_sources_expander(message: dict[str, Any]) -> None:
    """Render expandable source citations showing filename, type, page/slide, and retrieved text."""
    chunks: list[dict[str, Any]] = message.get("retrieved_chunks") or []
    sources: list[dict[str, Any]] = message.get("sources") or []
    meta: dict[str, Any] = message.get("metadata") or {}

    count = len(chunks) if chunks else len(sources)
    with st.expander(f"Source References & Retrieved Text ({count})", expanded=False):
        if chunks:
            for chunk in chunks:
                filename = chunk.get("filename", "Unknown file")
                file_type = chunk.get("file_type")
                loc_text = _format_location(chunk.get("page"), file_type)
                score = chunk.get("score")
                score_text = f" | Relevance: {score:.2f}" if isinstance(score, (int, float)) else ""
                type_badge = f" [{file_type.upper().lstrip('.')}]" if file_type else ""

                st.markdown(
                    f'<div class="source-card">'
                    f'<div class="source-meta">#{chunk.get("rank", "?")} — {filename}{type_badge} ({loc_text}{score_text})</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.write(chunk.get("text") or "_No excerpt text available._")
        elif sources:
            for src in sources:
                filename = src.get("filename", "Unknown file")
                file_type = src.get("file_type")
                loc_text = _format_location(src.get("page"), file_type)
                score = src.get("score")
                score_text = f" (relevance: {score:.2f})" if isinstance(score, (int, float)) else ""
                st.markdown(f"- **{filename}** — {loc_text}{score_text}")
        else:
            st.info("No knowledge base documents were used for this answer.")

        if meta:
            st.caption(
                f"Model: {meta.get('model', 'unknown')} | "
                f"Mode: {meta.get('mode', 'auto')} | "
                f"Top-K: {meta.get('top_k', 'N/A')}"
            )


def _submit_question(
    user: User,
    qa_service: QAService,
    question: str,
    conversation_id: str | None,
    options: QueryOptions,
    mode: str = "auto",
    attachments: list[dict[str, Any]] | None = None,
) -> None:
    try:
        conv, _, _ = qa_service.ask_question(
            user_id=user.id,
            question=question,
            conversation_id=conversation_id,
            options=options,
            mode=mode,
            attachments=attachments,
            request_id=uuid.uuid4().hex,
        )
        st.session_state["active_conversation_id"] = conv.id
        st.session_state["new_chat_mode"] = False
        st.query_params["chat"] = conv.id
        st.session_state.pop("inspected_citation", None)
    except StudyCompanionError as exc:
        st.error(f"Unable to answer right now: {exc}")


def _render_top_bar(
    user: User,
    materials: MaterialService,
    conv: Any,
    assistant_mode: str,
    qa_service: QAService,
    conversation_id: str | None,
) -> None:
    """Render a minimal ChatGPT/Gemini-style top context bar with quick Agent Mode toggle and Knowledge Base popover."""
    indexed_docs = materials.list_documents(user.id, status=STATUS_INDEXED)
    mode_labels = {
        "auto": "✦ AI Agent · Auto",
        "agent": "✦ AI Agent Mode",
        "general": "💡 General AI",
        "study_materials": "📚 Knowledge Base Only",
    }
    mode_badge = mode_labels.get(assistant_mode, "✦ AI Agent")
    chat_title = conv.title if conv is not None else "New Chat"

    bar_l, bar_toggle, bar_r = st.columns([3.2, 1.25, 1.35])
    with bar_l:
        st.markdown(
            f'<div class="chat-context-bar">'
            f'<span class="chat-context-title">{chat_title}</span>'
            f'<span class="chat-context-meta">{mode_badge}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with bar_toggle:
        is_agent_on = assistant_mode in {"auto", "agent"}
        toggled = st.toggle(
            "✦ Agent Mode",
            value=is_agent_on,
            key="chat_agent_mode_toggle",
            help="Toggle autonomous AI Agent tools (study tools, math, code inspection, study plans, and history search).",
        )
        if toggled != is_agent_on:
            st.session_state["pending_assistant_mode"] = "agent" if toggled else "general"
            st.rerun()
    with bar_r:
        with st.popover(f"📚 Knowledge ({len(indexed_docs)})", use_container_width=True):
            if indexed_docs:
                st.caption("Indexed documents available to the AI Agent:")
                for doc in indexed_docs[:10]:
                    ext = doc.file_type.upper().lstrip(".")
                    course_txt = f" · {doc.course_name}" if doc.course_name else ""
                    st.markdown(f"- **{doc.original_filename}** (`{ext}`, {doc.chunk_count} chunks{course_txt})")
                if len(indexed_docs) > 10:
                    st.caption(f"...and {len(indexed_docs) - 10} more document(s).")
            else:
                st.caption("No documents indexed yet. Attach files directly in chat or open Knowledge Base.")
            if st.button("Open Knowledge Base", key="popover_open_kb", use_container_width=True):
                st.session_state["nav_page"] = "Knowledge Base"
                st.rerun()

    if conv is not None and conv.attached_document_ids and assistant_mode != "general":
        doc_names = []
        for did in conv.attached_document_ids:
            try:
                doc_names.append(materials.get_document(user.id, did).original_filename)
            except StudyCompanionError:
                pass
        if doc_names:
            c_info, c_clr = st.columns([4, 1])
            c_info.caption("📎 In conversation scope: " + ", ".join(doc_names))
            if c_clr.button("Clear Scope", key=f"clr_conv_att_{conversation_id}", use_container_width=True):
                qa_service.update_conversation_settings(user.id, conversation_id, attached_document_ids=[])
                st.rerun()


def render_chat_interface(
    user: User,
    qa_service: QAService,
    materials: MaterialService,
    learning: LearningService | None,
    conversation_id: str | None,
    top_k: int,
    answer_style: str,
    assistant_mode: str,
    course_id: str | None,
    document_ids: list[str] | None,
    compare_documents: bool,
    stream_responses: bool = True,
) -> None:
    """Render clean ChatGPT/Gemini-inspired conversational AI interface with agent tools, citations, and attachments."""
    messages: list[MessageRecord] = []
    feedback_map: dict[str, Any] = {}
    conv = None
    if conversation_id:
        with st.spinner("Loading conversation..."):
            try:
                conv = qa_service.get_conversation(user.id, conversation_id)
                messages = qa_service.get_messages(user.id, conversation_id)
                feedback_map = qa_service.list_conversation_feedback(user.id, conversation_id)
            except StudyCompanionError as exc:
                st.error(f"Unable to load conversation: {exc}")
                st.session_state["active_conversation_id"] = None
                st.query_params.pop("chat", None)
                return

    _render_top_bar(
        user=user,
        materials=materials,
        conv=conv,
        assistant_mode=assistant_mode,
        qa_service=qa_service,
        conversation_id=conversation_id,
    )

    # Centered welcome screen for new conversations
    if not messages:
        st.markdown(
            '<div class="welcome-wrap">'
            '<div class="welcome-badge">✦ ASTU AI Assistant</div>'
            '<h1 class="welcome-heading">What can I help you understand today?</h1>'
            '<p class="welcome-sub">'
            "Ask anything, attach documents directly in the message bar, or search your knowledge base. "
            "The AI Agent automatically chooses the right tools and cites your sources."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        row1 = st.columns(3)
        row2 = st.columns(3)
        for idx, (label, suggestion_prompt, sug_mode) in enumerate(PROMPT_SUGGESTIONS):
            col = row1[idx] if idx < 3 else row2[idx - 3]
            if col.button(label, key=f"sug_btn_{idx}", use_container_width=True, help=suggestion_prompt):
                with st.spinner("Thinking..."):
                    _submit_question(
                        user=user,
                        qa_service=qa_service,
                        question=suggestion_prompt,
                        conversation_id=conversation_id,
                        options=QueryOptions(
                            top_k=top_k,
                            answer_style=answer_style,
                            course_id=course_id,
                            document_ids=document_ids,
                            compare_documents=compare_documents,
                        ),
                        mode=sug_mode if assistant_mode == "auto" else assistant_mode,
                    )
                st.rerun()

    window_limit = st.session_state.get("chat_msg_limit", 24)
    if len(messages) > window_limit:
        if st.button(f"Load earlier messages ({len(messages) - window_limit} hidden)", key="load_more_msgs"):
            st.session_state["chat_msg_limit"] = window_limit + 24
            st.rerun()
        visible_messages = messages[-window_limit:]
    else:
        visible_messages = messages

    last_assistant_idx = max(
        (i for i, m in enumerate(visible_messages) if m.role == "assistant"),
        default=-1,
    )

    for idx, msg in enumerate(visible_messages):
        with st.chat_message(msg.role):
            if msg.role == "user":
                if msg.attachments:
                    pills = " ".join(
                        f'<span class="attach-pill">📎 {a.get("filename", "file")}</span>'
                        for a in msg.attachments
                    )
                    st.markdown(pills, unsafe_allow_html=True)

                if st.session_state.get("editing_msg_id") == msg.id:
                    with st.form(f"edit_msg_form_{msg.id}"):
                        edited_txt = st.text_area("Edit message", value=msg.content, height=100)
                        ec1, ec2 = st.columns(2)
                        if ec1.form_submit_button("Save & Resend", type="primary", use_container_width=True):
                            try:
                                conv, _, _ = qa_service.edit_and_resend_message(
                                    user_id=user.id,
                                    conversation_id=msg.conversation_id,
                                    user_message_id=msg.id,
                                    new_content=edited_txt,
                                    options=QueryOptions(
                                        top_k=top_k,
                                        answer_style=answer_style,
                                        course_id=course_id,
                                        document_ids=document_ids,
                                        compare_documents=compare_documents,
                                    ),
                                    mode=assistant_mode,
                                )
                                st.session_state["active_conversation_id"] = conv.id
                                st.session_state.pop("editing_msg_id", None)
                                st.rerun()
                            except StudyCompanionError as exc:
                                st.error(str(exc))
                        if ec2.form_submit_button("Cancel", use_container_width=True):
                            st.session_state.pop("editing_msg_id", None)
                            st.rerun()
                else:
                    st.markdown(msg.content)
                    if msg.edited_at:
                        st.caption("_(edited)_")
                    if st.button("✏️ Edit", key=f"edit_btn_{msg.id}"):
                        st.session_state["editing_msg_id"] = msg.id
                        st.rerun()
                continue

            # Assistant message rendering
            meta = msg.metadata or {}
            used_docs = bool(meta.get("used_documents")) or bool(msg.sources)
            agent_used = bool(meta.get("agent_used"))
            tool_calls = meta.get("tool_calls") or []
            mode_badge = "📚 Knowledge Base" if used_docs else "💡 General AI"
            pills_html = ""
            if agent_used:
                pills_html += '<span class="mode-pill">✦ AI Agent</span>'
            pills_html += f'<span class="mode-pill">{mode_badge}</span>'
            if msg.status == "stopped":
                pills_html += '<span class="mode-pill">⏹ Stopped</span>'
            elif msg.status == "failed":
                pills_html += '<span class="mode-pill">⚠️ Failed</span>'
            for tc in tool_calls:
                tname = tc.get("tool_name", "")
                if tname:
                    pills_html += f'<span class="tool-pill">🛠️ {tname}</span>'
            st.markdown(pills_html, unsafe_allow_html=True)

            st.markdown(msg.content)

            pending_confirmations = [
                p for p in (meta.get("pending_confirmations") or []) if p.get("status") == "pending"
            ]
            for pending in pending_confirmations:
                act_id = str(pending.get("action_id") or "")
                with st.container(border=True):
                    st.warning(f"**Confirmation Required:** {pending.get('summary', 'Sensitive action')}")
                    c_ok, c_cancel = st.columns(2)
                    if c_ok.button(
                        "Confirm Action",
                        key=f"confirm_act_{msg.id}_{act_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            qa_service.execute_pending_agent_action(
                                user_id=user.id,
                                conversation_id=msg.conversation_id,
                                message_id=msg.id,
                                action_id=act_id,
                                confirm=True,
                            )
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))
                    if c_cancel.button(
                        "Cancel",
                        key=f"cancel_act_{msg.id}_{act_id}",
                        use_container_width=True,
                    ):
                        try:
                            qa_service.execute_pending_agent_action(
                                user_id=user.id,
                                conversation_id=msg.conversation_id,
                                message_id=msg.id,
                                action_id=act_id,
                                confirm=False,
                            )
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))

            summary = meta.get("sources_summary", "")
            if summary:
                st.caption(summary)

            _render_agent_activity_expander(meta)

            if msg.sources:
                _render_clickable_citations(
                    user=user,
                    msg_id=msg.id,
                    sources=msg.sources,
                    chunks=msg.retrieved_chunks,
                    materials=materials,
                )
            render_sources_expander(
                {
                    "sources": msg.sources,
                    "retrieved_chunks": msg.retrieved_chunks,
                    "metadata": meta,
                }
            )

            # Clean ChatGPT/Gemini-style response action bar
            existing_fb = feedback_map.get(msg.id)
            up_label = "👍 ✓" if (existing_fb and existing_fb.rating == "helpful") else "👍"
            dn_label = "👎 ✓" if (existing_fb and existing_fb.rating == "unhelpful") else "👎"

            ctrl_cols = st.columns([1.2, 1.4, 0.8, 0.8, 1.1])
            if ctrl_cols[0].button("📋 Copy", key=f"copy_btn_{msg.id}", use_container_width=True):
                cur_copy = st.session_state.get("copy_msg_id")
                st.session_state["copy_msg_id"] = None if cur_copy == msg.id else msg.id
            if ctrl_cols[1].button("🔄 Regenerate", key=f"regen_btn_{msg.id}", use_container_width=True):
                with st.spinner("Regenerating response..."):
                    try:
                        qa_service.regenerate_response(
                            user_id=user.id,
                            conversation_id=msg.conversation_id,
                            assistant_message_id=msg.id,
                            options=QueryOptions(
                                top_k=top_k,
                                answer_style=answer_style,
                                course_id=course_id,
                                document_ids=document_ids,
                                compare_documents=compare_documents,
                            ),
                            mode=assistant_mode,
                        )
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

            if msg.status != "failed":
                if ctrl_cols[2].button(up_label, key=f"fb_up_{msg.id}", use_container_width=True, help="Helpful"):
                    qa_service.rate_message(user.id, msg.id, "helpful", existing_fb.comment if existing_fb else "")
                    st.toast("Thanks for the feedback!")
                    st.rerun()
                if ctrl_cols[3].button(dn_label, key=f"fb_dn_{msg.id}", use_container_width=True, help="Needs improvement"):
                    qa_service.rate_message(user.id, msg.id, "unhelpful", existing_fb.comment if existing_fb else "")
                    st.toast("Feedback recorded.")
                    st.rerun()
            else:
                if ctrl_cols[2].button("🔁 Retry", key=f"retry_btn_{msg.id}", type="primary", use_container_width=True):
                    with st.spinner("Retrying..."):
                        try:
                            qa_service.retry_failed_message(
                                user_id=user.id,
                                conversation_id=msg.conversation_id,
                                assistant_message_id=msg.id,
                                options=QueryOptions(
                                    top_k=top_k,
                                    answer_style=answer_style,
                                    course_id=course_id,
                                    document_ids=document_ids,
                                    compare_documents=compare_documents,
                                ),
                            )
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))

            prior_user = next(
                (m.content for m in reversed(visible_messages[:idx]) if m.role == "user"),
                "ASTU AI Assistant Export",
            )
            if msg.status != "failed":
                with ctrl_cols[4].popover("⋯ More", use_container_width=True):
                    md_bytes = export_as_markdown(prior_user[:90], msg.content, msg.sources)
                    pdf_bytes = export_as_pdf(prior_user[:90], msg.content, msg.sources)
                    st.download_button(
                        "Export Markdown (.md)",
                        data=md_bytes,
                        file_name=f"answer_{msg.id[:8]}.md",
                        mime="text/markdown",
                        key=f"ans_md_{msg.id}",
                        use_container_width=True,
                    )
                    st.download_button(
                        "Export PDF (.pdf)",
                        data=pdf_bytes,
                        file_name=f"answer_{msg.id[:8]}.pdf",
                        mime="application/pdf",
                        key=f"ans_pdf_{msg.id}",
                        use_container_width=True,
                    )
                    if learning is not None and st.button("Save Bookmark", key=f"bm_msg_{msg.id}", use_container_width=True):
                        learning.create_bookmark(
                            user_id=user.id,
                            title=prior_user[:90],
                            content=msg.content,
                            course_id=course_id,
                            message_id=msg.id,
                            conversation_id=conversation_id,
                            sources=msg.sources,
                        )
                        st.toast("Saved to bookmarks.")
                    with st.form(f"fb_comment_form_{msg.id}"):
                        fb_comment = st.text_input(
                            "Feedback note",
                            value=existing_fb.comment if existing_fb else "",
                            placeholder="Optional comment...",
                        )
                        fb_choice = st.radio(
                            "Rating",
                            options=["helpful", "unhelpful"],
                            index=0 if (not existing_fb or existing_fb.rating == "helpful") else 1,
                            horizontal=True,
                        )
                        if st.form_submit_button("Save Feedback", use_container_width=True):
                            qa_service.rate_message(user.id, msg.id, fb_choice, fb_comment)
                            st.success("Feedback saved.")
                            st.rerun()

            if st.session_state.get("copy_msg_id") == msg.id:
                st.caption("Click the copy button in the top-right corner:")
                st.code(msg.content, language="markdown")

            if msg.status != "failed" and idx == last_assistant_idx:
                f1, f2, f3 = st.columns(3)
                if f1.button("Give an example", key=f"act_ex_{msg.id}", use_container_width=True):
                    with st.spinner("Generating example..."):
                        _submit_question(
                            user,
                            qa_service,
                            "Can you give a concrete example of this?",
                            conversation_id,
                            QueryOptions(
                                top_k=top_k,
                                answer_style=answer_style,
                                course_id=course_id,
                                document_ids=document_ids,
                                compare_documents=compare_documents,
                                follow_up_action="example",
                            ),
                            mode=assistant_mode,
                        )
                    st.rerun()
                if f2.button("Explain more simply", key=f"act_clar_{msg.id}", use_container_width=True):
                    with st.spinner("Simplifying..."):
                        _submit_question(
                            user,
                            qa_service,
                            "Can you clarify and explain that more simply?",
                            conversation_id,
                            QueryOptions(
                                top_k=top_k,
                                answer_style="simple",
                                course_id=course_id,
                                document_ids=document_ids,
                                compare_documents=compare_documents,
                                follow_up_action="clarify",
                            ),
                            mode=assistant_mode,
                        )
                    st.rerun()
                if f3.button("Key takeaways", key=f"act_exam_{msg.id}", use_container_width=True):
                    with st.spinner("Summarizing key takeaways..."):
                        _submit_question(
                            user,
                            qa_service,
                            "What are the key takeaways and distinctions for this topic?",
                            conversation_id,
                            QueryOptions(
                                top_k=top_k,
                                answer_style="exam_focused",
                                course_id=course_id,
                                document_ids=document_ids,
                                compare_documents=compare_documents,
                                follow_up_action="exam_tips",
                            ),
                            mode=assistant_mode,
                        )
                    st.rerun()

    # Unified multiline composer with Shift+Enter newline, Enter to send, and inline multi-file upload
    chat_val = st.chat_input(
        "Message ASTU AI Assistant (or attach PDF, DOCX, PPTX, TXT, MD, CSV, XLSX)...",
        accept_file="multiple",
        file_type=UPLOAD_EXTENSIONS,
        max_upload_size=max(1, int(materials.config.max_upload_size_bytes / (1024 * 1024))),
    )
    if not chat_val:
        return

    if isinstance(chat_val, str):
        cleaned_prompt = chat_val.strip()
        inline_files: list[Any] = []
    else:
        cleaned_prompt = (chat_val.text or "").strip()
        inline_files = list(getattr(chat_val, "files", None) or [])

    files_to_process: list[tuple[str | None, bytes, str | None]] = [
        (uf.name, uf.getvalue(), getattr(uf, "type", None)) for uf in inline_files
    ]

    if not cleaned_prompt and not files_to_process:
        st.warning("Please enter a message or attach a file.")
        return
    if not cleaned_prompt and files_to_process:
        cleaned_prompt = "Summarize and analyze the attached file(s)."

    attached_meta: list[dict[str, Any]] = []
    if files_to_process:
        progress = st.progress(0, text="Validating and indexing attached file(s)...")
        try:
            attached_meta, _ = qa_service.attach_files_in_chat(
                user_id=user.id,
                files=files_to_process,
                conversation_id=conversation_id,
                course_id=course_id,
            )
            progress.progress(100, text=f"Indexed {len(attached_meta)} attachment(s).")
        except StudyCompanionError as exc:
            progress.empty()
            st.error(f"Attachment error: {exc}")
            return

    opts = QueryOptions(
        top_k=top_k,
        answer_style=answer_style,
        course_id=course_id,
        document_ids=document_ids,
        compare_documents=compare_documents,
    )

    if stream_responses:
        with st.chat_message("user"):
            if attached_meta:
                st.markdown(
                    " ".join(f'<span class="attach-pill">📎 {a["filename"]}</span>' for a in attached_meta),
                    unsafe_allow_html=True,
                )
            st.markdown(cleaned_prompt)
        with st.chat_message("assistant"):
            try:
                status_box = (
                    st.status("✦ ASTU AI Agent is analyzing your request...", expanded=True)
                    if assistant_mode != "general"
                    else None
                )
                tool_logs: list[str] = []

                def _on_tool_status(msg_txt: str) -> None:
                    tool_logs.append(msg_txt)
                    if status_box is not None:
                        status_box.write(msg_txt)
                        status_box.update(label=f"✦ {msg_txt}", state="running")

                conv, token_stream, _, _, summary, _ = qa_service.ask_question_stream(
                    user_id=user.id,
                    question=cleaned_prompt,
                    conversation_id=conversation_id,
                    options=opts,
                    mode=assistant_mode,
                    attachments=attached_meta or None,
                    request_id=uuid.uuid4().hex,
                    on_tool_status=_on_tool_status,
                )
                if status_box is not None:
                    completed_steps = [
                        l for l in tool_logs if l.startswith("Completed:") or "reported an error" in l
                    ]
                    label = (
                        f"✦ Agent finished ({len(completed_steps)} step(s))"
                        if completed_steps
                        else "✦ Ready"
                    )
                    status_box.update(label=label, state="complete", expanded=False)
                stop_label = "⏹ Stop Agent" if assistant_mode != "general" else "⏹ Stop Generating"
                if st.button(stop_label, key=f"stop_gen_{conv.id}"):
                    qa_service.request_stop(user.id, conv.id)
                st.write_stream(token_stream)
                st.caption(summary)
                st.session_state["active_conversation_id"] = conv.id
                st.session_state["new_chat_mode"] = False
                st.query_params["chat"] = conv.id
                st.session_state.pop("inspected_citation", None)
            except StudyCompanionError as exc:
                st.error(f"Unable to answer right now: {exc}")
        st.rerun()

    with st.spinner("✦ ASTU AI Assistant is thinking..."):
        _submit_question(
            user=user,
            qa_service=qa_service,
            question=cleaned_prompt,
            conversation_id=conversation_id,
            options=opts,
            mode=assistant_mode,
            attachments=attached_meta or None,
        )
    st.rerun()
