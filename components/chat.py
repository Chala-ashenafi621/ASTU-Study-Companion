"""Modern conversational AI chat interface with streaming, stop/regenerate/edit/retry, attachments, and tools."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from auth.service import User
from config.prompts import ANSWER_STYLES, CHAT_TOOL_INSTRUCTIONS
from rag.pipeline import QueryOptions
from services.learning import LearningService
from services.materials import MaterialService
from services.qa import MessageRecord, QAService
from utils.error_utils import StudyCompanionError
from utils.export_utils import export_as_markdown, export_as_pdf
from utils.file_utils import format_file_size, validate_file_payload, validate_raw_filename

UPLOAD_EXTENSIONS = ["pdf", "docx", "txt", "md", "pptx", "csv", "xlsx"]

PROMPT_SUGGESTIONS: list[tuple[str, str, str]] = [
    ("Explain a CS Concept", "Explain Big-O time and space complexity with concrete Python code examples.", "general"),
    ("Debug Python Code", "Explain why binary search fails when mid = (low + high) // 2 or bounds are off-by-one, and show clean code.", "general"),
    ("Study Plan Strategy", "Help me structure a 5-day revision schedule for university midterm exams.", "general"),
    ("Summarize My Notes", "Summarize the key concepts and main takeaways from my uploaded study materials.", "study_materials"),
    ("Quiz Me on Materials", "Create a 5-question practice quiz from my uploaded course materials with answers.", "study_materials"),
    ("Extract Key Formulas", "List the most important definitions, rules, and formulas from my uploaded materials.", "study_materials"),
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

    st.markdown("**Citations** *(click any source to inspect)*:")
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
            st.info("No uploaded study materials were used for this answer.")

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


def _stage_and_validate_files(
    materials: MaterialService,
    uploaded_files: list[Any],
) -> list[dict[str, Any]]:
    staged = list(st.session_state.get("staged_chat_files") or [])
    existing_names = {item["name"] for item in staged}
    for uf in uploaded_files:
        if uf.name in existing_names:
            continue
        payload = uf.getvalue()
        mime = getattr(uf, "type", None)
        error_msg = ""
        try:
            clean_name = validate_raw_filename(uf.name, materials.config.allowed_extensions)
            validate_file_payload(
                filename=clean_name,
                payload=payload,
                max_size_bytes=materials.config.max_upload_size_bytes,
                allowed_extensions=materials.config.allowed_extensions,
                content_type=mime,
            )
        except StudyCompanionError as exc:
            error_msg = str(exc)
        staged.append(
            {
                "id": uuid.uuid4().hex[:10],
                "name": uf.name,
                "size": len(payload),
                "type": mime or "",
                "bytes": payload,
                "error": error_msg,
            }
        )
        existing_names.add(uf.name)
    st.session_state["staged_chat_files"] = staged
    return staged


def _render_attachment_tray(
    user: User,
    qa_service: QAService,
    materials: MaterialService,
    conversation_id: str | None,
    course_id: str | None,
) -> None:
    with st.expander("Attach Files & Preview (Optional)", expanded=bool(st.session_state.get("staged_chat_files"))):
        picked = st.file_uploader(
            "Select files to attach to your next message",
            type=UPLOAD_EXTENSIONS,
            accept_multiple_files=True,
            key="chat_tray_uploader",
            help="Supported: PDF, DOCX, PPTX, TXT, MD, CSV, XLSX.",
        )
        if picked:
            _stage_and_validate_files(materials, picked)

        staged: list[dict[str, Any]] = list(st.session_state.get("staged_chat_files") or [])
        if staged:
            st.caption("Staged attachments (validated before sending):")
            for item in staged:
                c1, c2, c3 = st.columns([4, 2, 1])
                ext = Path(item["name"]).suffix.upper().lstrip(".") or "FILE"
                if item["error"]:
                    c1.error(f"{item['name']} ({ext}, {format_file_size(item['size'])}) — {item['error']}")
                else:
                    c1.markdown(
                        f'<span class="attach-pill">📎 <strong>{item["name"]}</strong> · {ext} · {format_file_size(item["size"])} · Ready</span>',
                        unsafe_allow_html=True,
                    )
                c2.caption("Valid" if not item["error"] else "Invalid")
                if c3.button("Remove", key=f"rm_staged_{item['id']}", use_container_width=True):
                    st.session_state["staged_chat_files"] = [s for s in staged if s["id"] != item["id"]]
                    st.rerun()


def _render_chat_tools_bar(
    user: User,
    qa_service: QAService,
    conversation_id: str | None,
    course_id: str | None,
    document_ids: list[str] | None,
) -> None:
    with st.expander("Assistant Tools (Summarize, Quiz, Flashcards, Notes, Code Debug)", expanded=False):
        t_col1, t_col2 = st.columns([1, 2])
        tool_key = t_col1.selectbox(
            "Choose tool",
            options=list(CHAT_TOOL_INSTRUCTIONS.keys()),
            format_func=lambda k: k.replace("_", " ").title(),
            key="chat_tool_select",
        )
        tool_input = t_col2.text_area(
            "Topic, text, or code snippet (optional if documents are attached)",
            height=78,
            placeholder="Paste code to debug/explain, text to rewrite, or topic to summarize/quiz...",
            key="chat_tool_input",
        )
        if st.button("Run Tool in Chat", key="run_chat_tool_btn"):
            with st.spinner(f"Running {tool_key.replace('_', ' ')}..."):
                try:
                    conv, _ = qa_service.run_chat_tool(
                        user_id=user.id,
                        tool_name=tool_key,
                        user_input=tool_input,
                        conversation_id=conversation_id,
                        course_id=course_id,
                        document_ids=document_ids,
                    )
                    st.session_state["active_conversation_id"] = conv.id
                    st.session_state["new_chat_mode"] = False
                    st.query_params["chat"] = conv.id
                    st.rerun()
                except StudyCompanionError as exc:
                    st.error(str(exc))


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
    """Render full conversational AI chat interface with streaming, message controls, attachments, and tools."""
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

    if conv is not None and conv.attached_document_ids and assistant_mode != "general":
            doc_names = []
            for did in conv.attached_document_ids:
                try:
                    doc_names.append(materials.get_document(user.id, did).original_filename)
                except StudyCompanionError:
                    pass
            if doc_names:
                c_info, c_clr = st.columns([4, 1])
                c_info.caption("📎 Conversation attachments in scope: " + ", ".join(doc_names))
                if c_clr.button("Clear Scope", key=f"clr_conv_att_{conversation_id}", use_container_width=True):
                    qa_service.update_conversation_settings(user.id, conversation_id, attached_document_ids=[])
                    st.rerun()

    # Empty state with clickable prompt suggestions (Section 2 & 9)
    if not messages:
        st.markdown("#### How can I help you study today?")
        st.caption(
            "Ask any general question, paste code for debugging, or attach lecture notes below for citation-grounded answers."
        )
        row1 = st.columns(3)
        row2 = st.columns(3)
        for idx, (label, suggestion_prompt, sug_mode) in enumerate(PROMPT_SUGGESTIONS):
            col = row1[idx] if idx < 3 else row2[idx - 3]
            if col.button(label, key=f"sug_btn_{idx}", use_container_width=True, help=suggestion_prompt):
                with st.spinner("Generating response..."):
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
            mode_badge = "📚 Study Materials" if used_docs else "💡 General AI"
            status_badge = ""
            if msg.status == "stopped":
                status_badge = '<span class="mode-pill">⏹ Stopped</span>'
            elif msg.status == "failed":
                status_badge = '<span class="mode-pill">⚠️ Failed</span>'
            st.markdown(
                f'<span class="mode-pill">{mode_badge}</span>{status_badge}',
                unsafe_allow_html=True,
            )

            st.markdown(msg.content)

            style_label = ANSWER_STYLES.get(msg.answer_style, (msg.answer_style, ""))[0]
            summary = meta.get("sources_summary", "")
            if style_label or summary:
                caption_parts = [p for p in (f"Style: {style_label}" if style_label else "", summary) if p]
                st.caption(" · ".join(caption_parts))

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

            # Copy, Regenerate, Retry controls
            ctrl_cols = st.columns(4)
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
            if msg.status in {"failed", "stopped"}:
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

            if st.session_state.get("copy_msg_id") == msg.id:
                st.caption("Use the copy icon in the top-right corner of the box below:")
                st.code(msg.content, language="markdown")

            if msg.status != "failed":
                prior_user = next(
                    (m.content for m in reversed(visible_messages[:idx]) if m.role == "user"),
                    "ASTU Study Answer",
                )
                existing_fb = feedback_map.get(msg.id)
                fb_status = f" ({existing_fb.rating})" if existing_fb else ""
                with st.expander(f"Actions, Feedback{fb_status} & Export", expanded=False):
                    a1, a2, a3, a4 = st.columns(4)
                    if a1.button("👍 Helpful", key=f"fb_up_{msg.id}", use_container_width=True):
                        qa_service.rate_message(user.id, msg.id, "helpful", existing_fb.comment if existing_fb else "")
                        st.rerun()
                    if a2.button("👎 Unhelpful", key=f"fb_dn_{msg.id}", use_container_width=True):
                        qa_service.rate_message(user.id, msg.id, "unhelpful", existing_fb.comment if existing_fb else "")
                        st.rerun()
                    if learning is not None and a3.button("🔖 Bookmark", key=f"bm_msg_{msg.id}", use_container_width=True):
                        learning.create_bookmark(
                            user_id=user.id,
                            title=prior_user[:90],
                            content=msg.content,
                            course_id=course_id,
                            message_id=msg.id,
                            conversation_id=conversation_id,
                            sources=msg.sources,
                        )
                        st.toast("Bookmarked answer!")
                    if learning is not None and a4.button("🚩 Mark Difficult", key=f"dq_msg_{msg.id}", use_container_width=True):
                        src_ref = msg.sources[0]["filename"] if msg.sources else ""
                        learning.save_difficult_question(
                            user_id=user.id,
                            question=prior_user,
                            reference_answer=msg.content[:1000],
                            course_id=course_id,
                            source_ref=src_ref,
                        )
                        st.toast("Saved to Difficult Questions!")

                    with st.form(f"fb_comment_form_{msg.id}"):
                        fb_comment = st.text_input(
                            "Optional feedback comment",
                            value=existing_fb.comment if existing_fb else "",
                            placeholder="Was the answer clear or missing anything?",
                        )
                        fb_choice = st.radio(
                            "Rating",
                            options=["helpful", "unhelpful"],
                            index=0 if (not existing_fb or existing_fb.rating == "helpful") else 1,
                            horizontal=True,
                        )
                        if st.form_submit_button("Save Feedback"):
                            qa_service.rate_message(user.id, msg.id, fb_choice, fb_comment)
                            st.success("Feedback saved privately.")
                            st.rerun()

                    ex1, ex2 = st.columns(2)
                    md_bytes = export_as_markdown(prior_user[:90], msg.content, msg.sources)
                    pdf_bytes = export_as_pdf(prior_user[:90], msg.content, msg.sources)
                    ex1.download_button(
                        "Download Answer (.md)",
                        data=md_bytes,
                        file_name=f"answer_{msg.id[:8]}.md",
                        mime="text/markdown",
                        key=f"ans_md_{msg.id}",
                        use_container_width=True,
                    )
                    ex2.download_button(
                        "Download Answer (.pdf)",
                        data=pdf_bytes,
                        file_name=f"answer_{msg.id[:8]}.pdf",
                        mime="application/pdf",
                        key=f"ans_pdf_{msg.id}",
                        use_container_width=True,
                    )

                if idx == last_assistant_idx:
                    b1, b2, b3, b4 = st.columns(4)
                    if b1.button("Give an Example", key=f"act_ex_{msg.id}", use_container_width=True):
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
                    if b2.button("Clarify / Simplify", key=f"act_clar_{msg.id}", use_container_width=True):
                        with st.spinner("Clarifying..."):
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
                    if b3.button("Exam Tips", key=f"act_exam_{msg.id}", use_container_width=True):
                        with st.spinner("Extracting exam tips..."):
                            _submit_question(
                                user,
                                qa_service,
                                "What are the key exam points and distinctions for this topic?",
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
                    if b4.button("Save to Study Notes", key=f"act_save_{msg.id}", use_container_width=True):
                        first_doc_id = next(
                            (s.get("document_id") for s in msg.sources if s.get("document_id")),
                            None,
                        )
                        qa_service.save_study_note(
                            user_id=user.id,
                            title=prior_user[:90],
                            content=msg.content,
                            document_id=first_doc_id,
                            conversation_id=conversation_id,
                        )
                        st.success("Saved to Study Notes!")

    _render_attachment_tray(
        user=user,
        qa_service=qa_service,
        materials=materials,
        conversation_id=conversation_id,
        course_id=course_id,
    )
    _render_chat_tools_bar(
        user=user,
        qa_service=qa_service,
        conversation_id=conversation_id,
        course_id=course_id,
        document_ids=document_ids,
    )

    chat_val = st.chat_input(
        "Message ASTU Study Companion (or attach study files)...",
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

    staged_files = list(st.session_state.get("staged_chat_files") or [])
    if any(item.get("error") for item in staged_files):
        st.error("Please remove invalid staged attachments before sending.")
        return

    files_to_process: list[tuple[str | None, bytes, str | None]] = [
        (item["name"], item["bytes"], item.get("type"))
        for item in staged_files
    ]
    for uf in inline_files:
        files_to_process.append((uf.name, uf.getvalue(), getattr(uf, "type", None)))

    if not cleaned_prompt and not files_to_process:
        st.warning("Please enter a message or attach a file.")
        return
    if not cleaned_prompt and files_to_process:
        cleaned_prompt = "Summarize and analyze the attached study file(s)."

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
            progress.progress(100, text=f"Processed {len(attached_meta)} attachment(s).")
            st.session_state["staged_chat_files"] = []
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
                conv, token_stream, _, _, summary, _ = qa_service.ask_question_stream(
                    user_id=user.id,
                    question=cleaned_prompt,
                    conversation_id=conversation_id,
                    options=opts,
                    mode=assistant_mode,
                    attachments=attached_meta or None,
                    request_id=uuid.uuid4().hex,
                )
                if st.button("⏹ Stop Generating", key=f"stop_gen_{conv.id}"):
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

    with st.spinner("Thinking and retrieving relevant context..."):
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
