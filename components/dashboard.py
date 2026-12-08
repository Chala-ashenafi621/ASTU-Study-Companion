"""Personalized Learning Dashboard (F6) backed by real persisted user data."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from auth.service import User
from services.learning import LearningService


def render_dashboard_page(user: User, learning: LearningService) -> None:
    """Render real-time student learning metrics, charts, study plans, and recommendations."""
    st.subheader(f"Learning Dashboard — {user.name}")
    data = learning.get_dashboard_summary(user.id)
    progress = data["progress"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Courses", data["total_courses"])
    m2.metric("Study Materials", f"{data['indexed_documents']}/{data['total_documents']} indexed")
    m3.metric("Saved Bookmarks", data["total_bookmarks"])
    m4.metric(
        "Difficult Questions",
        f"{data['active_difficult_questions']} active",
        delta=f"{data['total_difficult_questions']} total",
        delta_color="off",
    )

    m5, m6, m7, m8 = st.columns(4)
    m5.metric(
        "Quiz & Exam Avg",
        f"{progress['average_percentage']:.1f}%" if progress["total_attempts"] else "No attempts",
        delta=(
            f"{progress['improvement_delta']:+.1f}% trend"
            if progress["improvement_delta"] is not None
            else None
        ),
    )
    m6.metric("Assessments Completed", progress["total_attempts"])
    m7.metric(
        "Study Plan Progress",
        f"{data['study_plan_progress_pct']:.0f}%",
        delta=f"{data['completed_plan_activities']}/{data['total_plan_activities']} activities",
        delta_color="off",
    )
    fc = data["flashcards"]
    m8.metric("Flashcards Known", f"{fc['known']}/{fc['total']}")

    st.divider()
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("#### Assessment Performance Over Time")
        attempts = progress["attempts"]
        if attempts:
            df = pd.DataFrame(
                [
                    {
                        "Attempt": idx + 1,
                        "Topic": a["topic"],
                        "Score (%)": a["percentage"],
                        "Mode": a["mode"].title(),
                    }
                    for idx, a in enumerate(attempts)
                ]
            )
            chart = (
                alt.Chart(df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("Attempt:O", title="Attempt #"),
                    y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
                    tooltip=["Attempt", "Topic", "Mode", "Score (%)"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Complete a quiz or practice exam in **Study Tools** to visualize your score trends.")

        st.markdown("#### Recommended Revision Activities")
        recs = data["recommendations"]
        if recs:
            for rec in recs:
                with st.container(border=True):
                    st.markdown(f"**{rec.topic}** · _{rec.course_name}_")
                    st.write(rec.reason)
                    st.caption("Suggested next steps: " + " | ".join(rec.suggested_actions))
        else:
            st.success("No weak areas detected yet. Keep completing quizzes, flashcards, and study plans!")

    with col_right:
        st.markdown("#### Recent Conversations")
        recent_convs = data["recent_conversations"]
        if recent_convs:
            for conv in recent_convs:
                c_l, c_r = st.columns([3, 1])
                c_l.markdown(f"**{conv.title}**")
                c_l.caption(conv.updated_at[:16].replace("T", " ") + " UTC")
                if c_r.button("Open", key=f"dash_open_conv_{conv.id}", use_container_width=True):
                    st.session_state["active_conversation_id"] = conv.id
                    st.session_state["nav_page"] = "Study Chat"
                    st.rerun()
        else:
            st.caption("No conversations yet.")

        st.divider()
        st.markdown("#### Study Plans Overview")
        plans = data["study_plans"]
        if plans:
            for plan in plans[:4]:
                st.markdown(f"**{plan.title}** ({plan.completed_count}/{len(plan.activities)})")
                st.progress(min(1.0, plan.progress_pct / 100.0))
        else:
            st.caption("Create a personalized study plan in **Bookmarks & Progress**.")

        st.divider()
        st.markdown("#### Recent Learning Activity")
        activities = data["recent_activities"]
        if activities:
            for act in activities[:6]:
                st.markdown(f"- **{act['type']}:** {act['title']} _({act['timestamp'][:10]})_")
        else:
            st.caption("Your recent quizzes, summaries, notes, and chats will appear here.")
