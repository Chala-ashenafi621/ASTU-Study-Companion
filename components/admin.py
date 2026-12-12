"""Administrator management, system health monitoring, and audit logs UI (G1, G2, G7)."""

from __future__ import annotations

import streamlit as st

from auth.service import AuthService, User
from utils.error_utils import StudyCompanionError
from utils.file_utils import format_file_size


def render_admin_page(user: User, auth_service: AuthService) -> None:
    """Render Admin Console (backend enforces administrator role on every call)."""
    if user.role != "admin":
        st.error("Administrator privileges are required.")
        return

    h_l, h_r = st.columns([4, 1.2])
    h_l.subheader("Administration & System Monitoring")
    if h_r.button("← Back to Chat", key="admin_back_to_chat", use_container_width=True):
        st.session_state["nav_page"] = "Chat"
        st.rerun()
    t_users, t_health, t_audit = st.tabs(["User Administration", "System Health & Errors", "Audit Logs"])

    with t_users:
        st.markdown("### G1. Registered Users")
        try:
            users = auth_service.admin_list_users(user.id)
        except StudyCompanionError as exc:
            st.error(str(exc))
            return

        for u in users:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
                c1.markdown(f"**{u['name']}** (`{u['email']}`)")
                c1.caption(
                    f"Role: `{u['role']}` · Status: `{u['status']}` · "
                    f"Docs: {u['document_count']} ({format_file_size(u['storage_bytes'])}) · "
                    f"AI calls (hr): {u['ai_calls_used']}"
                )
                if u["id"] != user.id:
                    new_status = "suspended" if u["status"] == "active" else "active"
                    btn_label = "Suspend" if u["status"] == "active" else "Reactivate"
                    if c2.button(btn_label, key=f"adm_stat_{u['id']}", use_container_width=True):
                        try:
                            auth_service.admin_set_user_status(user.id, u["id"], new_status)
                            st.success(f"Updated status for {u['email']} to {new_status}.")
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))

                    target_role = "admin" if u["role"] == "student" else "student"
                    role_label = "Promote to Admin" if u["role"] == "student" else "Set Student"
                    if c3.button(role_label, key=f"adm_role_{u['id']}", use_container_width=True):
                        try:
                            auth_service.admin_set_user_role(user.id, u["id"], target_role)
                            st.success(f"Updated role for {u['email']} to {target_role}.")
                            st.rerun()
                        except StudyCompanionError as exc:
                            st.error(str(exc))
                else:
                    c4.caption("Current Admin")

    with t_health:
        st.markdown("### G2. System Health & Operational Usage")
        health = auth_service.admin_get_system_health(user.id)
        u_s = health["users"]
        d_s = health["documents"]
        use_s = health["usage"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Users (Active/Total)", f"{u_s['active_users'] or 0}/{u_s['total_users'] or 0}")
        m2.metric("Indexed Docs", f"{d_s['indexed_documents'] or 0}/{d_s['total_documents'] or 0}")
        m3.metric("Total Storage", format_file_size(int(d_s["total_storage_bytes"] or 0)))
        m4.metric("Failed Docs", int(d_s["failed_documents"] or 0))

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Conversations", int(use_s["total_conversations"] or 0))
        m6.metric("Messages", int(use_s["total_messages"] or 0))
        m7.metric("Quiz/Exam Attempts", int(use_s["total_attempts"] or 0))
        m8.metric("Total Vector Chunks", int(d_s["total_chunks"] or 0))

        st.markdown("#### Document Processing Failures (Privacy-Safe)")
        failed_docs = health["failed_documents"]
        if failed_docs:
            for fd in failed_docs:
                st.error(f"[{fd['file_type']}] User `{fd['user_id'][:8]}...` · {fd['updated_at'][:19]} — {fd['error_message']}")
        else:
            st.success("No failed document indexing jobs.")

        st.markdown("#### Recent Application / AI Errors")
        errs = health["recent_errors"]
        if errs:
            for ev in errs:
                st.warning(f"{ev['created_at'][:19]} · `{ev['event_type']}` — {ev['message']}")
        else:
            st.success("No recent system error events logged.")

    with t_audit:
        st.markdown("### G7. Security & Administrative Audit Logs")
        logs = auth_service.admin_list_audit_logs(user.id, limit=100)
        if not logs:
            st.info("No audit events recorded yet.")
        else:
            for log in logs:
                st.write(
                    f"- `{log['created_at'][:19]}` · **{log['event_type']}** "
                    f"({log['severity']}) · actor=`{(log['actor_user_id'] or 'system')[:10]}` "
                    f"· details={log['details_json']}"
                )
