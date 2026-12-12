"""Knowledge Base and document organization UI component for ASTU AI Assistant."""

from __future__ import annotations

import streamlit as st

from auth.service import User
from rag.pipeline import UploadItemResult
from services.materials import (
    STATUS_FAILED,
    STATUS_INDEXED,
    STATUS_PROCESSING,
    STATUS_UPLOADED,
    CourseRecord,
    DocumentRecord,
    MaterialService,
)
from utils.error_utils import StudyCompanionError
from utils.file_utils import format_file_size

UPLOAD_EXTENSIONS = ["pdf", "docx", "txt", "md", "pptx", "csv", "xlsx"]

STATUS_BADGES = {
    STATUS_UPLOADED: "Uploaded",
    STATUS_PROCESSING: "Processing",
    STATUS_INDEXED: "Indexed",
    STATUS_FAILED: "Failed",
}


def _render_upload_notices(notices: list[UploadItemResult]) -> None:
    for item in notices:
        if item.status in {"indexed", "updated"}:
            st.success(item.message)
        elif item.status == "skipped_duplicate":
            st.info(f"{item.filename}: {item.message}")
        else:
            st.error(f"{item.filename}: {item.message}")


def _render_courses_section(user: User, materials: MaterialService) -> list[CourseRecord]:
    st.markdown("### Courses & Subjects")
    courses = materials.list_courses(user.id)

    with st.expander("Create or Manage Courses", expanded=not courses):
        col_create, col_manage = st.columns(2)
        with col_create:
            st.markdown("#### New Course")
            with st.form("create_course_form", clear_on_submit=True):
                c_name = st.text_input("Course name", placeholder="e.g., CSE2101 Data Structures")
                c_subject = st.text_input("Subject (optional)", placeholder="Computer Science")
                c_semester = st.text_input("Semester (optional)", placeholder="2026 Semester I")
                c_topic = st.text_input("Default topic (optional)", placeholder="Algorithms & Trees")
                if st.form_submit_button("Create Course", type="primary", use_container_width=True):
                    try:
                        materials.create_course(
                            user_id=user.id,
                            name=c_name,
                            subject=c_subject,
                            semester=c_semester,
                            topic=c_topic,
                        )
                        st.success(f"Course '{c_name.strip()}' created.")
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

        with col_manage:
            st.markdown("#### Rename / Delete Course")
            if not courses:
                st.caption("Create a course on the left to organize your documents.")
            else:
                course_map = {c.id: c for c in courses}
                selected_cid = st.selectbox(
                    "Select course",
                    options=list(course_map.keys()),
                    format_func=lambda cid: f"{course_map[cid].name} ({course_map[cid].semester or 'No semester'})",
                    key="manage_course_select",
                )
                sel = course_map[selected_cid]
                with st.form("rename_course_form"):
                    new_name = st.text_input("Course name", value=sel.name)
                    new_subject = st.text_input("Subject", value=sel.subject)
                    new_semester = st.text_input("Semester", value=sel.semester)
                    new_topic = st.text_input("Topic", value=sel.topic)
                    btn_l, btn_r = st.columns(2)
                    do_rename = btn_l.form_submit_button("Save Changes", use_container_width=True)
                    do_delete = btn_r.form_submit_button("Delete Course", use_container_width=True)
                    if do_rename:
                        try:
                            materials.rename_course(
                                user_id=user.id,
                                course_id=selected_cid,
                                new_name=new_name,
                                subject=new_subject,
                                semester=new_semester,
                                topic=new_topic,
                            )
                            st.success("Course updated.")
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))
                    if do_delete:
                        try:
                            materials.delete_course(user.id, selected_cid)
                            st.success(f"Deleted course '{sel.name}'. Documents were kept unassigned.")
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))

    return courses


def _render_upload_section(user: User, materials: MaterialService, courses: list[CourseRecord]) -> None:
    st.markdown("### Upload Study Materials")
    course_options = [""] + [c.id for c in courses]
    course_names = {c.id: c.name for c in courses}

    c1, c2, c3, c4 = st.columns(4)
    selected_course_id = c1.selectbox(
        "Assign to course",
        options=course_options,
        format_func=lambda cid: "Unassigned" if not cid else course_names[cid],
        key="upload_course_select",
    )
    subject = c2.text_input("Subject tag", placeholder="e.g., Algorithms", key="upload_subject")
    semester = c3.text_input("Semester", placeholder="e.g., Year 2 Sem 1", key="upload_semester")
    topic = c4.text_input("Topic", placeholder="e.g., Graph Search", key="upload_topic")

    uploaded_files = st.file_uploader(
        "Select one or more study files",
        type=UPLOAD_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, PPTX, TXT, MD, CSV, and XLSX.",
        key="materials_multi_uploader",
    )

    col_opt, col_btn = st.columns([2, 1])
    allow_reprocess = col_opt.checkbox(
        "Reprocess duplicates if identical content already exists",
        value=False,
        key="allow_reprocess_upload",
    )

    if col_btn.button(
        "Upload & Index Files",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ) and uploaded_files:
        progress_bar = st.progress(0, text="Preparing upload...")
        file_batch = [(uf.name, uf.getvalue(), getattr(uf, "type", None)) for uf in uploaded_files]

        def _on_progress(current: int, total: int, label: str) -> None:
            progress_bar.progress(int((current / max(total, 1)) * 90), text=label)

        with st.spinner("Validating, storing, and indexing documents..."):
            try:
                results = materials.upload_documents(
                    user_id=user.id,
                    files=file_batch,
                    course_id=selected_course_id or None,
                    subject=subject,
                    semester=semester,
                    topic=topic,
                    allow_reprocess=allow_reprocess,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(100, text="Upload & indexing complete.")
                st.session_state["last_upload_notices"] = results
                st.rerun()
            except StudyCompanionError as exc:
                progress_bar.empty()
                st.session_state["last_upload_notices"] = [
                    UploadItemResult(filename="Upload batch", status="error", message=str(exc))
                ]

    notices: list[UploadItemResult] = st.session_state.get("last_upload_notices") or []
    if notices:
        _render_upload_notices(notices)


def _render_document_card(
    user: User,
    doc: DocumentRecord,
    materials: MaterialService,
    courses: list[CourseRecord],
) -> None:
    badge = STATUS_BADGES.get(doc.status, doc.status.title())
    ext_label = doc.file_type.upper().lstrip(".")
    course_label = doc.course_name or "Unassigned"
    tags = [t for t in (doc.subject, doc.semester, doc.topic) if t]
    tag_line = f" | Tags: {' · '.join(tags)}" if tags else ""
    page_part = f" | {doc.page_info}" if doc.page_info else ""
    chunk_part = f" | {doc.chunk_count} chunks" if doc.status == STATUS_INDEXED else ""

    with st.container(border=True):
        head_l, head_r = st.columns([4, 1])
        with head_l:
            st.markdown(f"**{doc.original_filename}** · `{ext_label}` · **{badge}**")
            st.caption(
                f"Course: {course_label} | {format_file_size(doc.size_bytes)}{page_part}{chunk_part}{tag_line} | "
                f"Uploaded: {doc.uploaded_at[:10]}"
            )
            if doc.status == STATUS_FAILED and doc.error_message:
                st.error(f"Processing error: {doc.error_message}")

        with head_r:
            if doc.status in {STATUS_INDEXED, STATUS_FAILED, STATUS_UPLOADED}:
                if st.button("Reprocess", key=f"reproc_{doc.id}", use_container_width=True):
                    with st.spinner(f"Reprocessing '{doc.original_filename}'..."):
                        updated = materials.reprocess_document(user.id, doc.id)
                        if updated.status == STATUS_INDEXED:
                            st.success(f"Reprocessed '{updated.original_filename}'.")
                        else:
                            st.error(updated.error_message or "Reprocessing failed.")
                        st.rerun()

        act1, act2, act3, act4 = st.columns(4)
        with act1:
            if st.button("Preview", key=f"prev_btn_{doc.id}", use_container_width=True):
                current_preview = st.session_state.get("preview_doc_id")
                st.session_state["preview_doc_id"] = None if current_preview == doc.id else doc.id
        with act2:
            try:
                dl_name, dl_mime, dl_bytes = materials.download_document(user.id, doc.id)
                st.download_button(
                    "Download",
                    data=dl_bytes,
                    file_name=dl_name,
                    mime=dl_mime,
                    key=f"dl_btn_{doc.id}",
                    use_container_width=True,
                )
            except StudyCompanionError as exc:
                st.caption(str(exc))
        with act3:
            if st.button("Edit / Replace", key=f"edit_btn_{doc.id}", use_container_width=True):
                current_edit = st.session_state.get("edit_doc_id")
                st.session_state["edit_doc_id"] = None if current_edit == doc.id else doc.id
        with act4:
            if st.button("Delete", key=f"del_btn_{doc.id}", use_container_width=True):
                materials.delete_document(user.id, doc.id)
                if st.session_state.get("preview_doc_id") == doc.id:
                    st.session_state["preview_doc_id"] = None
                if st.session_state.get("edit_doc_id") == doc.id:
                    st.session_state["edit_doc_id"] = None
                st.success(f"Deleted '{doc.original_filename}' and removed its vectors from the index.")
                st.rerun()

        if st.session_state.get("preview_doc_id") == doc.id:
            try:
                preview = materials.preview_document(user.id, doc.id)
                with st.expander(f"Document Preview: {doc.original_filename}", expanded=True):
                    st.text_area(
                        "Extracted content preview",
                        value=preview.preview_text,
                        height=220,
                        disabled=True,
                        key=f"prev_area_{doc.id}",
                    )
                    if preview.truncated:
                        st.caption("Preview truncated to first 4,000 characters.")
            except StudyCompanionError as exc:
                st.error(f"Preview unavailable: {exc}")

        if st.session_state.get("edit_doc_id") == doc.id:
            with st.expander(f"Manage: {doc.original_filename}", expanded=True):
                c_rename, c_org = st.columns(2)
                with c_rename:
                    with st.form(f"rename_doc_form_{doc.id}"):
                        new_fn = st.text_input("Filename", value=doc.original_filename)
                        if st.form_submit_button("Rename File", use_container_width=True):
                            try:
                                materials.rename_document(user.id, doc.id, new_fn)
                                st.success("Filename updated.")
                                st.rerun()
                            except StudyCompanionError as exc:
                                st.error(str(exc))

                with c_org:
                    course_opts = [""] + [c.id for c in courses]
                    course_map = {c.id: c.name for c in courses}
                    curr_idx = course_opts.index(doc.course_id) if doc.course_id in course_opts else 0
                    with st.form(f"org_doc_form_{doc.id}"):
                        new_cid = st.selectbox(
                            "Course",
                            options=course_opts,
                            index=curr_idx,
                            format_func=lambda cid: "Unassigned" if not cid else course_map[cid],
                        )
                        new_subj = st.text_input("Subject", value=doc.subject)
                        new_sem = st.text_input("Semester", value=doc.semester)
                        new_top = st.text_input("Topic", value=doc.topic)
                        if st.form_submit_button("Update Metadata", use_container_width=True):
                            try:
                                materials.update_document_organization(
                                    user_id=user.id,
                                    document_id=doc.id,
                                    course_id=new_cid or None,
                                    subject=new_subj,
                                    semester=new_sem,
                                    topic=new_top,
                                )
                                st.success("Document metadata updated.")
                                st.rerun()
                            except StudyCompanionError as exc:
                                st.error(str(exc))

                st.markdown("##### Replace File Content")
                replacement = st.file_uploader(
                    "Upload replacement file",
                    type=UPLOAD_EXTENSIONS,
                    accept_multiple_files=False,
                    key=f"replace_up_{doc.id}",
                )
                if st.button(
                    "Replace & Re-index",
                    key=f"replace_btn_{doc.id}",
                    disabled=replacement is None,
                ) and replacement is not None:
                    try:
                        updated = materials.replace_document(
                            user_id=user.id,
                            document_id=doc.id,
                            raw_filename=replacement.name,
                            payload=replacement.getvalue(),
                            content_type=getattr(replacement, "type", None),
                        )
                        if updated.status == STATUS_INDEXED:
                            st.success(f"Replaced and indexed '{updated.original_filename}'.")
                            st.rerun()
                        else:
                            st.error(updated.error_message or "Replacement indexing failed.")
                    except StudyCompanionError as exc:
                        st.error(str(exc))


def render_materials_page(user: User, materials: MaterialService) -> None:
    """Render Knowledge Base document upload, indexing, preview, and organization view."""
    h_l, h_r = st.columns([4, 1.2])
    h_l.subheader("Knowledge Base")
    h_l.caption("Upload, inspect, and organize documents indexed for ASTU AI Assistant.")
    if h_r.button("← Back to Chat", key="kb_back_to_chat", use_container_width=True):
        st.session_state["nav_page"] = "Chat"
        st.rerun()
    courses = _render_courses_section(user, materials)
    st.divider()
    _render_upload_section(user, materials, courses)
    st.divider()

    st.markdown("### Your Documents")
    all_docs = materials.list_documents(user.id)
    if not all_docs:
        st.info("No documents uploaded yet in your private workspace. Upload files above to begin.")
        return

    f1, f2, f3 = st.columns(3)
    course_filter_opts = ["__all__", "__none__"] + [c.id for c in courses]
    course_names = {c.id: c.name for c in courses}
    filter_course = f1.selectbox(
        "Filter by course",
        options=course_filter_opts,
        format_func=lambda v: "All courses" if v == "__all__" else ("Unassigned" if v == "__none__" else course_names[v]),
        key="doc_filter_course",
    )
    filter_status = f2.selectbox(
        "Filter by status",
        options=["__all__", STATUS_INDEXED, STATUS_PROCESSING, STATUS_UPLOADED, STATUS_FAILED],
        format_func=lambda s: "All statuses" if s == "__all__" else STATUS_BADGES.get(s, s),
        key="doc_filter_status",
    )
    search_term = f3.text_input("Search filename / topic", key="doc_filter_search").strip().lower()

    filtered = []
    for d in all_docs:
        if filter_course == "__none__" and d.course_id is not None:
            continue
        if filter_course not in ("__all__", "__none__") and d.course_id != filter_course:
            continue
        if filter_status != "__all__" and d.status != filter_status:
            continue
        if search_term:
            hay = f"{d.original_filename} {d.subject} {d.semester} {d.topic} {d.course_name}".lower()
            if search_term not in hay:
                continue
        filtered.append(d)

    st.caption(f"Showing {len(filtered)} of {len(all_docs)} document(s).")
    page_size = 10
    total_filtered = len(filtered)
    if total_filtered > page_size:
        total_pages = (total_filtered + page_size - 1) // page_size
        cur_page = st.number_input(
            f"Document page (1-{total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key="materials_doc_page",
        )
        start_idx = (int(cur_page) - 1) * page_size
        page_docs = filtered[start_idx : start_idx + page_size]
    else:
        page_docs = filtered

    for doc in page_docs:
        _render_document_card(user, doc, materials, courses)
