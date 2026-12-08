"""Study Tools UI (D1-D6): AI Summaries, Quizzes, Flashcards, Practice Exams, Learning Explanations, and Study Notes."""

from __future__ import annotations

import time

import streamlit as st

from auth.service import User
from config.prompts import EXPLANATION_LEVELS, SUMMARY_STYLES
from services.learning import LearningService
from services.materials import STATUS_INDEXED, MaterialService
from services.study_tools import StudyToolsService
from utils.error_utils import StudyCompanionError
from utils.export_utils import export_as_markdown, export_as_pdf


def _course_and_doc_selectors(
    user: User,
    materials: MaterialService,
    prefix: str,
    allow_multi_docs: bool = False,
):
    courses = materials.list_courses(user.id)
    docs = materials.list_documents(user.id, status=STATUS_INDEXED)
    course_map = {c.id: c.name for c in courses}
    doc_map = {d.id: d.original_filename for d in docs}

    col1, col2 = st.columns(2)
    selected_course = col1.selectbox(
        "Course (optional)",
        options=[""] + [c.id for c in courses],
        format_func=lambda cid: "All courses" if not cid else course_map[cid],
        key=f"{prefix}_course",
    )
    filtered_docs = [d for d in docs if not selected_course or d.course_id == selected_course]
    filtered_ids = [d.id for d in filtered_docs]

    if allow_multi_docs:
        selected_docs = col2.multiselect(
            "Documents",
            options=filtered_ids,
            default=filtered_ids[:2],
            format_func=lambda did: doc_map[did],
            key=f"{prefix}_docs",
        )
        return (selected_course or None), selected_docs

    selected_doc = col2.selectbox(
        "Document",
        options=[""] + filtered_ids,
        format_func=lambda did: "All matching documents" if not did else doc_map[did],
        key=f"{prefix}_doc",
    )
    return (selected_course or None), (selected_doc or None)


def _render_summaries_tab(user: User, materials: MaterialService, tools: StudyToolsService) -> None:
    st.markdown("### D1. AI Summaries")
    course_id, doc_id = _course_and_doc_selectors(user, materials, "sum")
    c1, c2, c3 = st.columns(3)
    scope = c1.selectbox(
        "Summary scope",
        options=["whole", "chapter", "section", "selection"],
        format_func=lambda s: {
            "whole": "Whole Document(s)",
            "chapter": "Specific Chapter",
            "section": "Specific Section / Slide / Sheet",
            "selection": "Selected Text Excerpt",
        }[s],
        key="sum_scope",
    )
    style = c2.selectbox(
        "Summary style",
        options=list(SUMMARY_STYLES.keys()),
        format_func=lambda k: SUMMARY_STYLES[k][0],
        key="sum_style",
    )
    topic = c3.text_input("Topic focus (optional)", key="sum_topic")

    chapter_or_section = ""
    selected_text = ""
    if scope in {"chapter", "section"}:
        chapter_or_section = st.text_input(
            f"Enter {scope} number, heading, or keyword",
            placeholder="e.g., Chapter 2 or Page 3 or Merge Sort",
            key="sum_chap",
        )
    elif scope == "selection":
        selected_text = st.text_area("Paste selected study text to summarize", height=130, key="sum_sel_text")

    if st.button("Generate & Save Summary", type="primary", key="btn_gen_sum"):
        with st.spinner("Generating grounded summary..."):
            try:
                rec = tools.generate_summary(
                    user_id=user.id,
                    document_id=doc_id,
                    course_id=course_id,
                    scope=scope,
                    style=style,
                    chapter_or_section=chapter_or_section,
                    selected_text=selected_text,
                    topic=topic,
                )
                st.success(f"Saved summary: {rec.title}")
                st.rerun()
            except StudyCompanionError as exc:
                st.error(str(exc))

    st.divider()
    st.markdown("#### Saved Summaries")
    summaries = tools.list_summaries(user.id)
    if not summaries:
        st.info("No summaries saved yet.")
        return

    for s in summaries:
        with st.expander(f"{s.title} ({SUMMARY_STYLES.get(s.style, (s.style,))[0]} · {s.created_at[:10]})", expanded=False):
            st.markdown(s.content)
            if s.sources:
                st.caption("Sources: " + ", ".join(f"{src.get('filename')} ({src.get('page') or 'N/A'})" for src in s.sources))
            d1, d2, d3 = st.columns(3)
            md_bytes = export_as_markdown(s.title, s.content, s.sources, [f"Style: {s.style}", f"Scope: {s.scope}"])
            pdf_bytes = export_as_pdf(s.title, s.content, s.sources, [f"Style: {s.style}", f"Scope: {s.scope}"])
            d1.download_button("Export Markdown", data=md_bytes, file_name=f"summary_{s.id[:8]}.md", mime="text/markdown", key=f"sum_md_{s.id}")
            d2.download_button("Export PDF", data=pdf_bytes, file_name=f"summary_{s.id[:8]}.pdf", mime="application/pdf", key=f"sum_pdf_{s.id}")
            if d3.button("Delete Summary", key=f"del_sum_{s.id}"):
                tools.delete_summary(user.id, s.id)
                st.rerun()


def _render_quiz_tab(user: User, materials: MaterialService, tools: StudyToolsService, learning: LearningService) -> None:
    st.markdown("### D2. AI Quiz Generator")
    course_id, doc_id = _course_and_doc_selectors(user, materials, "quiz")
    c1, c2, c3, c4 = st.columns(4)
    topic = c1.text_input("Topic (optional)", key="quiz_topic")
    difficulty = c2.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1, key="quiz_diff")
    num_q = c3.slider("Questions", min_value=1, max_value=15, value=5, key="quiz_num")
    q_types = c4.multiselect(
        "Question types",
        options=["mcq", "true_false", "short_answer"],
        default=["mcq", "true_false", "short_answer"],
        key="quiz_types",
    )

    if st.button("Generate Quiz", type="primary", key="btn_gen_quiz"):
        with st.spinner("Generating grounded quiz questions..."):
            try:
                quiz = tools.generate_quiz(
                    user_id=user.id,
                    course_id=course_id,
                    document_id=doc_id,
                    topic=topic,
                    difficulty=difficulty,
                    num_questions=num_q,
                    question_types=q_types,
                )
                st.session_state["active_quiz_id"] = quiz.id
                st.session_state.pop("last_quiz_result", None)
                st.success(f"Generated quiz '{quiz.title}' ({quiz.question_count} questions).")
                st.rerun()
            except StudyCompanionError as exc:
                st.error(str(exc))

    quizzes = tools.list_quizzes(user.id)
    if not quizzes:
        st.info("Generate a quiz above to practice.")
        return

    quiz_map = {q.id: q for q in quizzes}
    default_qid = st.session_state.get("active_quiz_id")
    qids = list(quiz_map.keys())
    sel_idx = qids.index(default_qid) if default_qid in qids else 0
    selected_qid = st.selectbox(
        "Select quiz to take",
        options=qids,
        index=sel_idx,
        format_func=lambda qid: f"{quiz_map[qid].title} ({quiz_map[qid].difficulty}, {quiz_map[qid].question_count} Qs)",
        key="quiz_pick",
    )
    quiz = quiz_map[selected_qid]

    with st.form(f"take_quiz_form_{quiz.id}"):
        answers: dict[int, str] = {}
        for idx, q in enumerate(quiz.questions):
            st.markdown(f"**Q{idx + 1}. ({q['question_type']})** {q['question']}")
            if q["question_type"] in {"mcq", "true_false"} and q.get("options"):
                answers[idx] = st.radio(
                    f"Answer Q{idx + 1}",
                    options=q["options"],
                    index=None,
                    key=f"q_ans_{quiz.id}_{idx}",
                    label_visibility="collapsed",
                ) or ""
            else:
                answers[idx] = st.text_input(f"Your answer for Q{idx + 1}", key=f"q_ans_{quiz.id}_{idx}")

        if st.form_submit_button("Submit Quiz", type="primary"):
            result = tools.submit_quiz_attempt(user.id, quiz.id, answers)
            st.session_state["last_quiz_result"] = result

    last_res = st.session_state.get("last_quiz_result")
    if last_res and last_res.assessment_id == quiz.id:
        st.success(f"Score: {last_res.score:.1f}/{last_res.max_score:.0f} ({last_res.percentage:.1f}%)")
        for item in last_res.feedback:
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                st.markdown(f"{icon} **Q{item['index'] + 1}: {item['question']}**")
                st.write(f"Your answer: `{item['user_answer'] or 'Blank'}` | Expected: `{item['correct_answer']}`")
                st.caption(f"Explanation: {item['explanation']} (Source: {item['source_ref']})")
                if st.button("Save to Difficult Questions", key=f"dq_from_quiz_{last_res.id}_{item['index']}"):
                    learning.save_difficult_question(
                        user_id=user.id,
                        question=item["question"],
                        reference_answer=item["correct_answer"],
                        explanation=item["explanation"],
                        course_id=quiz.course_id,
                        topic=quiz.topic or quiz.title,
                        source_ref=item["source_ref"],
                    )
                    st.toast("Saved to Difficult Questions!")


def _render_flashcards_tab(user: User, materials: MaterialService, tools: StudyToolsService) -> None:
    st.markdown("### D3. Flashcards & Spaced Revision")
    course_id, doc_id = _course_and_doc_selectors(user, materials, "fc")

    col_gen, col_man = st.columns(2)
    with col_gen:
        st.markdown("#### Auto-Generate from Materials")
        fc_topic = st.text_input("Topic (optional)", key="fc_gen_topic")
        fc_count = st.slider("Number of cards", min_value=1, max_value=20, value=6, key="fc_gen_count")
        if st.button("Generate Flashcards", type="primary", key="btn_gen_fc"):
            with st.spinner("Generating flashcards..."):
                try:
                    cards = tools.generate_flashcards(
                        user_id=user.id,
                        course_id=course_id,
                        document_id=doc_id,
                        topic=fc_topic,
                        num_cards=fc_count,
                    )
                    st.success(f"Created {len(cards)} flashcards.")
                    st.rerun()
                except StudyCompanionError as exc:
                    st.error(str(exc))

    with col_man:
        st.markdown("#### Create Flashcard Manually")
        with st.form("manual_fc_form", clear_on_submit=True):
            m_q = st.text_input("Question / Prompt")
            m_a = st.text_area("Answer", height=80)
            m_topic = st.text_input("Topic", value=fc_topic)
            if st.form_submit_button("Add Flashcard"):
                try:
                    tools.create_flashcard(user.id, m_q, m_a, course_id=course_id, topic=m_topic)
                    st.success("Flashcard added.")
                    st.rerun()
                except StudyCompanionError as exc:
                    st.error(str(exc))

    st.divider()
    st.markdown("#### Revision Deck")
    f_col1, f_col2 = st.columns(2)
    filter_mastery = f_col1.selectbox(
        "Filter by mastery",
        options=["all", "learning", "difficult", "known"],
        key="fc_filter_mastery",
    )
    all_cards = tools.list_flashcards(
        user.id,
        course_id=course_id,
        mastery_status=None if filter_mastery == "all" else filter_mastery,
    )
    if not all_cards:
        st.info("No flashcards match the current filter.")
        return

    idx = st.session_state.get("fc_deck_idx", 0) % len(all_cards)
    card = all_cards[idx]
    f_col2.caption(f"Card {idx + 1} of {len(all_cards)} · Mastery: **{card.mastery_status.upper()}** · Reviews: {card.review_count}")

    st.markdown(
        f'<div class="flashcard-face"><strong>Question ({card.topic or "General"}):</strong><br/>{card.question}</div>',
        unsafe_allow_html=True,
    )
    show_ans = st.checkbox("Reveal Answer", key=f"fc_reveal_{card.id}")
    if show_ans:
        st.markdown(
            f'<div class="flashcard-face"><strong>Answer:</strong><br/>{card.answer}<br/>'
            f'<small>Source: {card.source_ref or "Manual"}</small></div>',
            unsafe_allow_html=True,
        )

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("Mark Known", key=f"fc_known_{card.id}", use_container_width=True):
        tools.set_flashcard_mastery(user.id, card.id, "known")
        st.session_state["fc_deck_idx"] = idx + 1
        st.rerun()
    if b2.button("Mark Learning", key=f"fc_learn_{card.id}", use_container_width=True):
        tools.set_flashcard_mastery(user.id, card.id, "learning")
        st.session_state["fc_deck_idx"] = idx + 1
        st.rerun()
    if b3.button("Mark Difficult", key=f"fc_diff_{card.id}", use_container_width=True):
        tools.set_flashcard_mastery(user.id, card.id, "difficult")
        st.session_state["fc_deck_idx"] = idx + 1
        st.rerun()
    if b4.button("Next Card", key=f"fc_next_{card.id}", use_container_width=True):
        st.session_state["fc_deck_idx"] = idx + 1
        st.rerun()
    if b5.button("Delete Card", key=f"fc_del_{card.id}", use_container_width=True):
        tools.delete_flashcard(user.id, card.id)
        st.rerun()

    with st.expander("Edit Current Flashcard", expanded=False):
        with st.form(f"edit_fc_form_{card.id}"):
            eq = st.text_input("Question", value=card.question)
            ea = st.text_area("Answer", value=card.answer)
            et = st.text_input("Topic", value=card.topic)
            if st.form_submit_button("Save Card Changes"):
                tools.update_flashcard(user.id, card.id, eq, ea, course_id=card.course_id, topic=et)
                st.success("Updated flashcard.")
                st.rerun()


def _render_practice_exam_tab(user: User, materials: MaterialService, tools: StudyToolsService, learning: LearningService) -> None:
    st.markdown("### D4. Practice Exams")
    course_id, doc_ids = _course_and_doc_selectors(user, materials, "exam", allow_multi_docs=True)
    c1, c2, c3, c4 = st.columns(4)
    topic = c1.text_input("Exam topic / focus", key="exam_topic")
    difficulty = c2.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1, key="exam_diff")
    num_q = c3.slider("Questions", min_value=2, max_value=20, value=6, key="exam_num")
    timer_mins = c4.number_input("Timer (minutes, 0 = untimed)", min_value=0, max_value=180, value=15, key="exam_timer")
    q_types = st.multiselect(
        "Question types",
        options=["mcq", "true_false", "short_answer"],
        default=["mcq", "true_false", "short_answer"],
        key="exam_types",
    )

    if st.button("Generate Practice Exam", type="primary", key="btn_gen_exam"):
        with st.spinner("Generating practice exam..."):
            try:
                exam = tools.generate_practice_exam(
                    user_id=user.id,
                    course_id=course_id,
                    document_ids=doc_ids or None,
                    topic=topic,
                    difficulty=difficulty,
                    num_questions=num_q,
                    question_types=q_types,
                    time_limit_minutes=int(timer_mins),
                )
                st.session_state["active_exam_id"] = exam.id
                st.session_state["exam_started_at"] = time.time()
                st.session_state.pop("last_exam_result", None)
                st.rerun()
            except StudyCompanionError as exc:
                st.error(str(exc))

    exams = tools.list_practice_exams(user.id)
    if not exams:
        st.info("Generate a practice exam above.")
        return

    exam_map = {e.id: e for e in exams}
    eids = list(exam_map.keys())
    cur_eid = st.session_state.get("active_exam_id")
    sel_eid = st.selectbox(
        "Select practice exam",
        options=eids,
        index=eids.index(cur_eid) if cur_eid in eids else 0,
        format_func=lambda eid: f"{exam_map[eid].title} ({exam_map[eid].difficulty}, {len(exam_map[eid].questions)} Qs)",
        key="exam_pick",
    )
    exam = exam_map[sel_eid]

    if "exam_started_at" not in st.session_state:
        st.session_state["exam_started_at"] = time.time()
    elapsed = int(time.time() - st.session_state["exam_started_at"])
    timed_out = False
    if exam.time_limit_minutes > 0:
        remaining = exam.time_limit_minutes * 60 - elapsed
        if remaining <= 0:
            timed_out = True
            st.warning("Exam timer elapsed! Submitting now will record this attempt as timed out.")
        else:
            st.info(f"Exam Timer: {remaining // 60}m {remaining % 60:02d}s remaining (Elapsed: {elapsed}s)")

    with st.form(f"exam_form_{exam.id}"):
        answers: dict[int, str] = {}
        for idx, q in enumerate(exam.questions):
            st.markdown(f"**Q{idx + 1}. ({q['question_type']})** {q['question']}")
            if q["question_type"] in {"mcq", "true_false"} and q.get("options"):
                answers[idx] = st.radio(
                    f"Exam Q{idx + 1}",
                    options=q["options"],
                    index=None,
                    key=f"ex_ans_{exam.id}_{idx}",
                    label_visibility="collapsed",
                ) or ""
            else:
                answers[idx] = st.text_input(f"Answer for Q{idx + 1}", key=f"ex_ans_{exam.id}_{idx}")

        if st.form_submit_button("Submit Practice Exam", type="primary"):
            res = tools.submit_practice_exam(
                user.id,
                exam.id,
                answers,
                duration_seconds=elapsed,
                timed_out=timed_out,
            )
            st.session_state["last_exam_result"] = res

    res = st.session_state.get("last_exam_result")
    if res and res.assessment_id == exam.id:
        st.success(f"Exam Result: {res.score:.1f}/{res.max_score:.0f} ({res.percentage:.1f}%) · Time: {res.duration_seconds}s")
        for item in res.feedback:
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                st.markdown(f"{icon} **Q{item['index'] + 1}: {item['question']}**")
                st.write(f"Your answer: `{item['user_answer'] or 'Blank'}` | Expected: `{item['correct_answer']}`")
                st.caption(f"Feedback: {item['explanation']} (Source: {item['source_ref']})")
                if not item["is_correct"] and st.button("Save Difficult Question", key=f"dq_exam_{res.id}_{item['index']}"):
                    learning.save_difficult_question(
                        user_id=user.id,
                        question=item["question"],
                        reference_answer=item["correct_answer"],
                        explanation=item["explanation"],
                        course_id=exam.course_id,
                        topic=exam.topic or exam.title,
                        source_ref=item["source_ref"],
                    )
                    st.toast("Saved to Difficult Questions!")

    past_attempts = tools.list_attempts(user.id, assessment_id=exam.id)
    if past_attempts:
        with st.expander(f"Previous Attempts ({len(past_attempts)})", expanded=False):
            for att in past_attempts:
                st.write(f"- {att.created_at[:19].replace('T', ' ')} UTC — **{att.percentage:.1f}%** ({att.score:.1f}/{att.max_score:.0f}, {att.duration_seconds}s)")


def _render_explanations_tab(user: User, materials: MaterialService, tools: StudyToolsService) -> None:
    st.markdown("### D5. Learning Explanations")
    course_id, doc_ids = _course_and_doc_selectors(user, materials, "exp", allow_multi_docs=True)
    c1, c2, c3 = st.columns([2, 1, 1])
    concept = c1.text_input("Concept or topic to explain", placeholder="e.g., Divide and Conquer vs Dynamic Programming", key="exp_concept")
    level = c2.selectbox(
        "Explanation depth",
        options=list(EXPLANATION_LEVELS.keys()),
        index=1,
        format_func=lambda k: EXPLANATION_LEVELS[k][0],
        key="exp_level",
    )
    step_by_step = c3.checkbox("Step-by-step", value=True, key="exp_steps")
    include_examples = st.checkbox("Include examples & analogies grounded in materials", value=True, key="exp_examples")

    if st.button("Explain Concept", type="primary", key="btn_gen_exp"):
        with st.spinner("Generating grounded explanation..."):
            try:
                res = tools.generate_learning_explanation(
                    user_id=user.id,
                    concept=concept,
                    level=level,
                    step_by_step=step_by_step,
                    include_examples=include_examples,
                    course_id=course_id,
                    document_ids=doc_ids or None,
                )
                st.session_state["last_explanation"] = res
            except StudyCompanionError as exc:
                st.error(str(exc))

    last_exp = st.session_state.get("last_explanation")
    if last_exp is not None:
        with st.container(border=True):
            st.markdown(f"**{last_exp.concept}** · Level: _{EXPLANATION_LEVELS[last_exp.level][0]}_")
            st.markdown(last_exp.explanation)
            st.caption(last_exp.sources_summary)

        followup = st.text_input("Ask a follow-up question about this explanation", key="exp_followup_input")
        if st.button("Ask Follow-up", key="btn_exp_followup") and followup.strip():
            with st.spinner("Answering follow-up..."):
                try:
                    res2 = tools.generate_learning_explanation(
                        user_id=user.id,
                        concept=last_exp.concept,
                        level=last_exp.level,
                        step_by_step=last_exp.step_by_step,
                        include_examples=last_exp.include_examples,
                        course_id=course_id,
                        document_ids=doc_ids or None,
                        followup_question=followup,
                        prior_explanation=last_exp.explanation,
                    )
                    st.session_state["last_explanation"] = res2
                    st.rerun()
                except StudyCompanionError as exc:
                    st.error(str(exc))


def _render_study_notes_tab(user: User, materials: MaterialService, tools: StudyToolsService) -> None:
    st.markdown("### D6. Structured Study Notes")
    course_id, doc_id = _course_and_doc_selectors(user, materials, "notes")
    c1, c2 = st.columns(2)
    topic = c1.text_input("Topic / Key concepts", key="notes_topic")
    chapter = c2.text_input("Chapter / Section (optional)", key="notes_chapter")

    if st.button("Generate Structured Study Notes", type="primary", key="btn_gen_notes"):
        with st.spinner("Generating structured study notes..."):
            try:
                note = tools.generate_study_notes(
                    user_id=user.id,
                    document_id=doc_id,
                    course_id=course_id,
                    topic=topic,
                    chapter=chapter,
                )
                st.success(f"Generated and saved '{note.title}'.")
                st.rerun()
            except StudyCompanionError as exc:
                st.error(str(exc))

    st.divider()
    notes = tools.list_study_notes(user.id)
    if not notes:
        st.info("No study notes saved yet.")
        return

    for note in notes:
        with st.expander(f"{note.title} ({note.updated_at[:10]})", expanded=False):
            with st.form(f"edit_note_form_{note.id}"):
                nt = st.text_input("Title", value=note.title)
                nc = st.text_area("Content (Markdown)", value=note.content, height=220)
                if st.form_submit_button("Save Edits"):
                    tools.update_study_note(user.id, note.id, nt, nc, course_id=note.course_id, topic=note.topic, chapter=note.chapter)
                    st.success("Study note updated.")
                    st.rerun()
            e1, e2, e3 = st.columns(3)
            md_bytes = export_as_markdown(note.title, note.content, note.sources)
            pdf_bytes = export_as_pdf(note.title, note.content, note.sources)
            e1.download_button("Export Markdown", data=md_bytes, file_name=f"notes_{note.id[:8]}.md", mime="text/markdown", key=f"note_md_{note.id}")
            e2.download_button("Export PDF", data=pdf_bytes, file_name=f"notes_{note.id[:8]}.pdf", mime="application/pdf", key=f"note_pdf_{note.id}")
            if e3.button("Delete Note", key=f"del_snote_{note.id}"):
                tools.delete_study_note(user.id, note.id)
                st.rerun()


def render_study_tools_page(
    user: User,
    materials: MaterialService,
    tools: StudyToolsService,
    learning: LearningService,
) -> None:
    """Render tabbed Study Tools workspace (Summaries, Quizzes, Flashcards, Practice Exams, Explanations, Study Notes)."""
    st.subheader("AI Study Tools")
    t1, t2, t3, t4, t5, t6 = st.tabs(
        ["Summaries", "Quiz Generator", "Flashcards", "Practice Exams", "Explanations", "Study Notes"]
    )
    with t1:
        _render_summaries_tab(user, materials, tools)
    with t2:
        _render_quiz_tab(user, materials, tools, learning)
    with t3:
        _render_flashcards_tab(user, materials, tools)
    with t4:
        _render_practice_exam_tab(user, materials, tools, learning)
    with t5:
        _render_explanations_tab(user, materials, tools)
    with t6:
        _render_study_notes_tab(user, materials, tools)
