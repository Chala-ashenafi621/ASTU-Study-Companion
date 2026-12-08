"""Personalized Learning Hub (F1-F5): Bookmarks, Difficult Questions, Progress Charts, Study Plans, and Recommendations."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from auth.service import User
from services.learning import LearningService
from services.materials import MaterialService
from utils.error_utils import StudyCompanionError


def render_learning_hub_page(
    user: User,
    materials: MaterialService,
    learning: LearningService,
) -> None:
    """Render Bookmarks, Difficult Questions, Learning Progress, Study Plans, and Revision Recommendations."""
    st.subheader("Bookmarks & Personalized Learning")
    courses = materials.list_courses(user.id)
    course_map = {c.id: c.name for c in courses}

    t1, t2, t3, t4, t5 = st.tabs(
        ["Bookmarks", "Difficult Questions", "Learning Progress", "Study Plans", "Revision Recommendations"]
    )

    with t1:
        st.markdown("### F1. Bookmarked AI Responses")
        bookmarks = learning.list_bookmarks(user.id)
        if not bookmarks:
            st.info("Bookmark helpful AI answers directly from **Study Chat**.")
        else:
            for bm in bookmarks:
                c_label = course_map.get(bm.course_id, "Unassigned") if bm.course_id else "Unassigned"
                with st.expander(f"{bm.title} · {c_label}" + (f" · {bm.topic}" if bm.topic else ""), expanded=False):
                    if bm.description:
                        st.caption(bm.description)
                    st.markdown(bm.content)
                    with st.form(f"edit_bm_{bm.id}"):
                        nt = st.text_input("Bookmark title", value=bm.title)
                        nd = st.text_input("Description", value=bm.description)
                        ntop = st.text_input("Topic", value=bm.topic)
                        opts = [""] + [c.id for c in courses]
                        nc = st.selectbox(
                            "Course",
                            options=opts,
                            index=opts.index(bm.course_id) if bm.course_id in opts else 0,
                            format_func=lambda cid: "Unassigned" if not cid else course_map[cid],
                        )
                        c_save, c_del = st.columns(2)
                        if c_save.form_submit_button("Save Bookmark"):
                            learning.update_bookmark(user.id, bm.id, nt, nd, course_id=nc or None, topic=ntop)
                            st.success("Bookmark updated.")
                            st.rerun()
                        if c_del.form_submit_button("Remove Bookmark"):
                            learning.delete_bookmark(user.id, bm.id)
                            st.rerun()

    with t2:
        st.markdown("### F2. Difficult Questions Practice")
        with st.expander("Add a Difficult Question Manually", expanded=False):
            with st.form("add_dq_form", clear_on_submit=True):
                dq_q = st.text_area("Question")
                dq_a = st.text_area("Reference answer")
                dq_e = st.text_area("Explanation / notes")
                dq_c = st.selectbox(
                    "Course",
                    options=[""] + [c.id for c in courses],
                    format_func=lambda cid: "Unassigned" if not cid else course_map[cid],
                )
                dq_t = st.text_input("Topic")
                if st.form_submit_button("Save Question", type="primary"):
                    try:
                        learning.save_difficult_question(user.id, dq_q, dq_a, dq_e, course_id=dq_c or None, topic=dq_t)
                        st.success("Saved difficult question.")
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

        show_mastered = st.checkbox("Include mastered questions", value=True, key="dq_show_mastered")
        dqs = learning.list_difficult_questions(user.id, include_mastered=show_mastered)
        if not dqs:
            st.info("No difficult questions saved yet.")
        else:
            for dq in dqs:
                badge = "Mastered ✅" if dq.mastered else "Needs Practice"
                with st.container(border=True):
                    st.markdown(f"**{dq.question}** · `{badge}` (Practiced {dq.practice_count}x)")
                    if dq.topic or dq.source_ref:
                        st.caption(f"Topic: {dq.topic or 'General'} | Source: {dq.source_ref or 'N/A'}")
                    if st.checkbox("Show Answer & Explanation", key=f"dq_rev_{dq.id}"):
                        st.write(f"**Answer:** {dq.reference_answer or 'N/A'}")
                        if dq.explanation:
                            st.caption(dq.explanation)
                    b1, b2, b3 = st.columns(3)
                    if b1.button("Practice (Keep Active)", key=f"dq_prac_{dq.id}"):
                        learning.record_difficult_question_practice(user.id, dq.id, mastered=False)
                        st.rerun()
                    if b2.button("Mark Mastered" if not dq.mastered else "Unmark Mastered", key=f"dq_mast_{dq.id}"):
                        learning.record_difficult_question_practice(user.id, dq.id, mastered=not dq.mastered)
                        st.rerun()
                    if b3.button("Delete", key=f"dq_del_{dq.id}"):
                        learning.delete_difficult_question(user.id, dq.id)
                        st.rerun()

    with t3:
        st.markdown("### F3. Learning Progress & Score History")
        prog = learning.get_learning_progress(user.id)
        if prog["total_attempts"] == 0:
            st.info("No quiz or practice exam attempts recorded yet.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Attempts", prog["total_attempts"])
            c2.metric("Average Score", f"{prog['average_percentage']:.1f}%")
            c3.metric("Best Score", f"{prog['best_percentage']:.1f}%")
            c4.metric(
                "Trend",
                f"{prog['improvement_delta']:+.1f}%" if prog["improvement_delta"] is not None else "Need 2+ attempts",
            )

            df_topic = pd.DataFrame(prog["by_topic"])
            if not df_topic.empty:
                bar = (
                    alt.Chart(df_topic)
                    .mark_bar()
                    .encode(
                        x=alt.X("topic:N", title="Topic"),
                        y=alt.Y("average_pct:Q", title="Average Score (%)", scale=alt.Scale(domain=[0, 100])),
                        tooltip=["topic", "attempts", "average_pct", "latest_pct"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(bar, use_container_width=True)

            st.markdown("#### Attempt History")
            for att in reversed(prog["attempts"]):
                st.write(
                    f"- **{att['mode'].title()}** · {att['topic']} ({att['course_name']}) — "
                    f"**{att['percentage']:.1f}%** ({att['score']:.1f}/{att['max_score']:.0f}) on {att['created_at'][:10]}"
                )

    with t4:
        st.markdown("### F4. Personalized Study Plans")
        with st.expander("Create New Study Plan", expanded=False):
            with st.form("create_plan_form", clear_on_submit=True):
                p_title = st.text_input("Plan title", placeholder="e.g., CSE2101 Midterm Prep")
                p_goal = st.text_input("Goal", placeholder="Master graph traversal and dynamic programming")
                p_course = st.selectbox(
                    "Course (optional)",
                    options=[""] + [c.id for c in courses],
                    format_func=lambda cid: "General" if not cid else course_map[cid],
                )
                p_topic = st.text_input("Topic", placeholder="Graphs & DP")
                p_date = st.date_input("Target completion date")
                p_acts = st.text_area("Study activities (one per line)", placeholder="Read lecture slides\nGenerate exam-focused summary\nComplete 10-question practice quiz")
                if st.form_submit_button("Create Study Plan", type="primary"):
                    try:
                        act_lines = [line.strip() for line in p_acts.splitlines() if line.strip()]
                        learning.create_study_plan(
                            user_id=user.id,
                            title=p_title,
                            goal=p_goal,
                            course_id=p_course or None,
                            topic=p_topic,
                            target_date=str(p_date),
                            activities=act_lines,
                        )
                        st.success("Study plan created.")
                        st.rerun()
                    except StudyCompanionError as exc:
                        st.error(str(exc))

        plans = learning.list_study_plans(user.id)
        if not plans:
            st.info("Create a study plan above to track goals and study activities.")
        else:
            for plan in plans:
                with st.container(border=True):
                    top_l, top_r = st.columns([5, 1])
                    top_l.markdown(f"**{plan.title}** · Target: `{plan.target_date or 'Flexible'}`")
                    top_l.caption(f"Goal: {plan.goal} ({plan.completed_count}/{len(plan.activities)} completed · {plan.progress_pct:.0f}%)")
                    if top_r.button("Delete", key=f"del_plan_{plan.id}"):
                        learning.delete_study_plan(user.id, plan.id)
                        st.rerun()
                    st.progress(min(1.0, plan.progress_pct / 100.0))

                    for act in plan.activities:
                        checked = st.checkbox(act.title, value=act.completed, key=f"plan_act_{act.id}")
                        if checked != act.completed:
                            learning.toggle_activity_completed(user.id, act.id, checked)
                            st.rerun()

                    with st.form(f"add_act_{plan.id}", clear_on_submit=True):
                        new_act = st.text_input("Add study activity", key=f"new_act_in_{plan.id}")
                        if st.form_submit_button("Add Activity") and new_act.strip():
                            learning.add_plan_activity(user.id, plan.id, new_act)
                            st.rerun()

    with t5:
        st.markdown("### F5. Revision Recommendations")
        recs = learning.get_revision_recommendations(user.id)
        if not recs:
            st.info("No revision priorities flagged yet. Recommendations appear automatically based on difficult questions, quiz/exam scores, and flashcard mastery.")
        else:
            for rec in recs:
                with st.container(border=True):
                    st.markdown(f"**{rec.topic}** · _{rec.course_name}_")
                    st.write(f"**Why recommended:** {rec.reason}")
                    st.caption("Suggested activities: " + " · ".join(rec.suggested_actions))
