"""Personalized learning services: Bookmarks (F1), Difficult Questions (F2), Progress (F3), Study Plans (F4), Recommendations (F5), and Dashboard (F6)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from services.materials import STATUS_INDEXED, MaterialService
from services.qa import QAService
from storage.database import Database, utc_now_iso
from utils.error_utils import AuthorizationError, ValidationError


@dataclass(frozen=True)
class BookmarkRecord:
    id: str
    user_id: str
    course_id: str | None
    topic: str
    message_id: str | None
    conversation_id: str | None
    title: str
    description: str
    content: str
    sources: list[dict[str, Any]]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class DifficultQuestionRecord:
    id: str
    user_id: str
    course_id: str | None
    topic: str
    question: str
    reference_answer: str
    explanation: str
    mastered: bool
    practice_count: int
    source_ref: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StudyPlanActivityRecord:
    id: str
    plan_id: str
    user_id: str
    title: str
    completed: bool
    completed_at: str | None
    sort_order: int


@dataclass(frozen=True)
class StudyPlanRecord:
    id: str
    user_id: str
    course_id: str | None
    topic: str
    title: str
    goal: str
    target_date: str
    created_at: str
    updated_at: str
    activities: list[StudyPlanActivityRecord]

    @property
    def completed_count(self) -> int:
        return sum(1 for a in self.activities if a.completed)

    @property
    def progress_pct(self) -> float:
        if not self.activities:
            return 0.0
        return round((self.completed_count / len(self.activities)) * 100.0, 1)


@dataclass(frozen=True)
class RevisionRecommendation:
    course_id: str | None
    course_name: str
    topic: str
    reason: str
    suggested_actions: list[str]
    priority_score: int


class LearningService:
    """User-isolated personalized learning tracker, planner, and analytics engine."""

    def __init__(
        self,
        db: Database,
        materials: MaterialService,
        qa: QAService,
    ) -> None:
        self.db = db
        self.materials = materials
        self.qa = qa

    # --- F1. Bookmarks ---

    @staticmethod
    def _row_to_bookmark(row) -> BookmarkRecord:
        return BookmarkRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            topic=row["topic"] or "",
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            title=row["title"],
            description=row["description"] or "",
            content=row["content"],
            sources=json.loads(row["sources_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_bookmark(
        self,
        user_id: str,
        title: str,
        content: str,
        description: str = "",
        course_id: str | None = None,
        topic: str = "",
        message_id: str | None = None,
        conversation_id: str | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> BookmarkRecord:
        clean_title = " ".join((title or "").split())[:120]
        clean_content = (content or "").strip()
        if not clean_title:
            raise ValidationError("Bookmark title cannot be empty.")
        if not clean_content:
            raise ValidationError("Bookmark content cannot be empty.")
        if course_id:
            self.materials.get_course(user_id, course_id)
        if conversation_id:
            self.qa.get_conversation(user_id, conversation_id)
        if message_id:
            with self.db.transaction() as conn:
                m_row = conn.execute(
                    "SELECT id FROM messages WHERE id = ? AND user_id = ?",
                    (message_id, user_id),
                ).fetchone()
                if m_row is None:
                    raise AuthorizationError("Message not found or access denied.")

        bid = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO bookmarks (
                    id, user_id, course_id, topic, message_id, conversation_id,
                    title, description, content, sources_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bid,
                    user_id,
                    course_id,
                    topic.strip()[:80],
                    message_id,
                    conversation_id,
                    clean_title,
                    description.strip()[:400],
                    clean_content,
                    json.dumps(sources or []),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM bookmarks WHERE id = ?", (bid,)).fetchone()
        return self._row_to_bookmark(row)

    def get_bookmark(self, user_id: str, bookmark_id: str) -> BookmarkRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM bookmarks WHERE id = ? AND user_id = ?",
                (bookmark_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Bookmark not found or access denied.")
        return self._row_to_bookmark(row)

    def list_bookmarks(
        self,
        user_id: str,
        course_id: str | None = None,
        topic: str | None = None,
    ) -> list[BookmarkRecord]:
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if course_id:
            clauses.append("course_id = ?")
            params.append(course_id)
        if topic:
            clauses.append("lower(topic) = lower(?)")
            params.append(topic.strip())
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM bookmarks WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
        return [self._row_to_bookmark(r) for r in rows]

    def update_bookmark(
        self,
        user_id: str,
        bookmark_id: str,
        title: str,
        description: str = "",
        course_id: str | None = None,
        topic: str = "",
    ) -> BookmarkRecord:
        self.get_bookmark(user_id, bookmark_id)
        if course_id:
            self.materials.get_course(user_id, course_id)
        clean_title = " ".join((title or "").split())[:120]
        if not clean_title:
            raise ValidationError("Bookmark title cannot be empty.")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE bookmarks
                SET title = ?, description = ?, course_id = ?, topic = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (clean_title, description.strip()[:400], course_id, topic.strip()[:80], now, bookmark_id, user_id),
            )
        return self.get_bookmark(user_id, bookmark_id)

    def delete_bookmark(self, user_id: str, bookmark_id: str) -> None:
        self.get_bookmark(user_id, bookmark_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM bookmarks WHERE id = ? AND user_id = ?", (bookmark_id, user_id))

    # --- F2. Difficult Questions ---

    @staticmethod
    def _row_to_difficult(row) -> DifficultQuestionRecord:
        return DifficultQuestionRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            topic=row["topic"] or "",
            question=row["question"],
            reference_answer=row["reference_answer"] or "",
            explanation=row["explanation"] or "",
            mastered=bool(row["mastered"]),
            practice_count=int(row["practice_count"] or 0),
            source_ref=row["source_ref"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def save_difficult_question(
        self,
        user_id: str,
        question: str,
        reference_answer: str = "",
        explanation: str = "",
        course_id: str | None = None,
        topic: str = "",
        source_ref: str = "",
    ) -> DifficultQuestionRecord:
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValidationError("Question text cannot be empty.")
        if course_id:
            self.materials.get_course(user_id, course_id)

        dq_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO difficult_questions (
                    id, user_id, course_id, topic, question, reference_answer, explanation,
                    mastered, practice_count, source_ref, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)
                """,
                (
                    dq_id,
                    user_id,
                    course_id,
                    topic.strip()[:80],
                    clean_q,
                    reference_answer.strip(),
                    explanation.strip(),
                    source_ref.strip()[:160],
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM difficult_questions WHERE id = ?", (dq_id,)).fetchone()
        return self._row_to_difficult(row)

    def get_difficult_question(self, user_id: str, question_id: str) -> DifficultQuestionRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM difficult_questions WHERE id = ? AND user_id = ?",
                (question_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Difficult question not found or access denied.")
        return self._row_to_difficult(row)

    def list_difficult_questions(
        self,
        user_id: str,
        course_id: str | None = None,
        topic: str | None = None,
        include_mastered: bool = True,
    ) -> list[DifficultQuestionRecord]:
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if course_id:
            clauses.append("course_id = ?")
            params.append(course_id)
        if topic:
            clauses.append("lower(topic) = lower(?)")
            params.append(topic.strip())
        if not include_mastered:
            clauses.append("mastered = 0")
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM difficult_questions WHERE {' AND '.join(clauses)} ORDER BY mastered ASC, updated_at DESC",
                tuple(params),
            ).fetchall()
        return [self._row_to_difficult(r) for r in rows]

    def record_difficult_question_practice(
        self,
        user_id: str,
        question_id: str,
        mastered: bool,
    ) -> DifficultQuestionRecord:
        self.get_difficult_question(user_id, question_id)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE difficult_questions
                SET mastered = ?, practice_count = practice_count + 1, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (1 if mastered else 0, now, question_id, user_id),
            )
        return self.get_difficult_question(user_id, question_id)

    def delete_difficult_question(self, user_id: str, question_id: str) -> None:
        self.get_difficult_question(user_id, question_id)
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM difficult_questions WHERE id = ? AND user_id = ?",
                (question_id, user_id),
            )

    # --- F3. Learning Progress ---

    def get_learning_progress(self, user_id: str) -> dict[str, Any]:
        """Compute attempt history, per-course/topic mastery, and multi-attempt improvement."""
        courses = {c.id: c.name for c in self.materials.list_courses(user_id)}
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_attempts WHERE user_id = ? ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()

        attempts = [
            {
                "id": r["id"],
                "assessment_id": r["assessment_id"],
                "course_id": r["course_id"],
                "course_name": courses.get(r["course_id"], "Unassigned"),
                "topic": r["topic"] or "General",
                "mode": r["mode"],
                "score": float(r["score"]),
                "max_score": float(r["max_score"]),
                "percentage": float(r["percentage"]),
                "duration_seconds": int(r["duration_seconds"] or 0),
                "timed_out": bool(r["timed_out"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

        if not attempts:
            return {
                "total_attempts": 0,
                "average_percentage": 0.0,
                "best_percentage": 0.0,
                "latest_percentage": 0.0,
                "improvement_delta": None,
                "attempts": [],
                "by_course": [],
                "by_topic": [],
            }

        pcts = [a["percentage"] for a in attempts]
        avg_pct = round(sum(pcts) / len(pcts), 1)
        improvement = None
        if len(pcts) >= 2:
            mid = max(1, len(pcts) // 2)
            early_avg = sum(pcts[:mid]) / len(pcts[:mid])
            recent_avg = sum(pcts[mid:]) / len(pcts[mid:])
            improvement = round(recent_avg - early_avg, 1)

        by_course_map: dict[str, list[float]] = {}
        by_topic_map: dict[str, list[float]] = {}
        for a in attempts:
            by_course_map.setdefault(a["course_name"], []).append(a["percentage"])
            by_topic_map.setdefault(a["topic"], []).append(a["percentage"])

        by_course = [
            {
                "course": k,
                "attempts": len(v),
                "average_pct": round(sum(v) / len(v), 1),
                "latest_pct": v[-1],
            }
            for k, v in by_course_map.items()
        ]
        by_topic = [
            {
                "topic": k,
                "attempts": len(v),
                "average_pct": round(sum(v) / len(v), 1),
                "latest_pct": v[-1],
                "delta": round(v[-1] - v[0], 1) if len(v) >= 2 else None,
            }
            for k, v in by_topic_map.items()
        ]

        return {
            "total_attempts": len(attempts),
            "average_percentage": avg_pct,
            "best_percentage": max(pcts),
            "latest_percentage": pcts[-1],
            "improvement_delta": improvement,
            "attempts": attempts,
            "by_course": by_course,
            "by_topic": by_topic,
        }

    # --- F4. Study Plans ---

    def _load_plan(self, conn, user_id: str, plan_row) -> StudyPlanRecord:
        act_rows = conn.execute(
            """
            SELECT * FROM study_plan_activities
            WHERE plan_id = ? AND user_id = ?
            ORDER BY sort_order ASC, id ASC
            """,
            (plan_row["id"], user_id),
        ).fetchall()
        activities = [
            StudyPlanActivityRecord(
                id=a["id"],
                plan_id=a["plan_id"],
                user_id=a["user_id"],
                title=a["title"],
                completed=bool(a["completed"]),
                completed_at=a["completed_at"],
                sort_order=int(a["sort_order"]),
            )
            for a in act_rows
        ]
        return StudyPlanRecord(
            id=plan_row["id"],
            user_id=plan_row["user_id"],
            course_id=plan_row["course_id"],
            topic=plan_row["topic"] or "",
            title=plan_row["title"],
            goal=plan_row["goal"],
            target_date=plan_row["target_date"] or "",
            created_at=plan_row["created_at"],
            updated_at=plan_row["updated_at"],
            activities=activities,
        )

    def create_study_plan(
        self,
        user_id: str,
        title: str,
        goal: str,
        course_id: str | None = None,
        topic: str = "",
        target_date: str = "",
        activities: list[str] | None = None,
    ) -> StudyPlanRecord:
        clean_title = " ".join((title or "").split())[:120]
        clean_goal = (goal or "").strip()[:400]
        if not clean_title:
            raise ValidationError("Study plan title cannot be empty.")
        if not clean_goal:
            raise ValidationError("Study plan goal cannot be empty.")
        if course_id:
            self.materials.get_course(user_id, course_id)

        plan_id = uuid.uuid4().hex
        now = utc_now_iso()
        clean_activities = [a.strip()[:160] for a in (activities or []) if a and a.strip()]

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO study_plans (id, user_id, course_id, topic, title, goal, target_date, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (plan_id, user_id, course_id, topic.strip()[:80], clean_title, clean_goal, target_date.strip()[:32], now, now),
            )
            for idx, act_title in enumerate(clean_activities):
                conn.execute(
                    """
                    INSERT INTO study_plan_activities (id, plan_id, user_id, title, completed, completed_at, sort_order)
                    VALUES (?, ?, ?, ?, 0, NULL, ?)
                    """,
                    (uuid.uuid4().hex, plan_id, user_id, act_title, idx),
                )
            row = conn.execute("SELECT * FROM study_plans WHERE id = ?", (plan_id,)).fetchone()
            return self._load_plan(conn, user_id, row)

    def get_study_plan(self, user_id: str, plan_id: str) -> StudyPlanRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM study_plans WHERE id = ? AND user_id = ?",
                (plan_id, user_id),
            ).fetchone()
            if row is None:
                raise AuthorizationError("Study plan not found or access denied.")
            return self._load_plan(conn, user_id, row)

    def list_study_plans(self, user_id: str) -> list[StudyPlanRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM study_plans WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
            return [self._load_plan(conn, user_id, r) for r in rows]

    def add_plan_activity(self, user_id: str, plan_id: str, title: str) -> StudyPlanRecord:
        plan = self.get_study_plan(user_id, plan_id)
        clean_act = " ".join((title or "").split())[:160]
        if not clean_act:
            raise ValidationError("Activity description cannot be empty.")
        next_order = len(plan.activities)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO study_plan_activities (id, plan_id, user_id, title, completed, completed_at, sort_order)
                VALUES (?, ?, ?, ?, 0, NULL, ?)
                """,
                (uuid.uuid4().hex, plan_id, user_id, clean_act, next_order),
            )
            conn.execute("UPDATE study_plans SET updated_at = ? WHERE id = ?", (now, plan_id))
        return self.get_study_plan(user_id, plan_id)

    def toggle_activity_completed(
        self,
        user_id: str,
        activity_id: str,
        completed: bool,
    ) -> StudyPlanRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT id, plan_id FROM study_plan_activities WHERE id = ? AND user_id = ?",
                (activity_id, user_id),
            ).fetchone()
            if row is None:
                raise AuthorizationError("Study plan activity not found or access denied.")
            conn.execute(
                "UPDATE study_plan_activities SET completed = ?, completed_at = ? WHERE id = ? AND user_id = ?",
                (1 if completed else 0, now if completed else None, activity_id, user_id),
            )
            conn.execute("UPDATE study_plans SET updated_at = ? WHERE id = ?", (now, row["plan_id"]))
            plan_id = row["plan_id"]
        return self.get_study_plan(user_id, plan_id)

    def delete_study_plan(self, user_id: str, plan_id: str) -> None:
        self.get_study_plan(user_id, plan_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM study_plans WHERE id = ? AND user_id = ?", (plan_id, user_id))

    # --- F5. Revision Recommendations ---

    def get_revision_recommendations(self, user_id: str) -> list[RevisionRecommendation]:
        """Recommend grounded revision topics strictly from observed weak quiz scores, difficult questions, and flashcards."""
        courses = {c.id: c.name for c in self.materials.list_courses(user_id)}
        difficult = self.list_difficult_questions(user_id, include_mastered=False)
        progress = self.get_learning_progress(user_id)
        with self.db.transaction() as conn:
            fc_rows = conn.execute(
                """
                SELECT course_id, topic, mastery_status, COUNT(*) AS cnt
                FROM flashcards
                WHERE user_id = ? AND mastery_status IN ('difficult', 'learning')
                GROUP BY course_id, topic, mastery_status
                """,
                (user_id,),
            ).fetchall()

        buckets: dict[tuple[str | None, str], dict[str, Any]] = {}

        def _get_bucket(cid: str | None, topic_str: str) -> dict[str, Any]:
            clean_topic = (topic_str or "General Review").strip() or "General Review"
            key = (cid, clean_topic.lower())
            if key not in buckets:
                buckets[key] = {
                    "course_id": cid,
                    "course_name": courses.get(cid, "All / Unassigned") if cid else "All / Unassigned",
                    "topic": clean_topic,
                    "reasons": [],
                    "actions": set(),
                    "score": 0,
                }
            return buckets[key]

        # 1. Unmastered difficult questions
        dq_counts: dict[tuple[str | None, str], int] = {}
        for dq in difficult:
            k = (dq.course_id, (dq.topic or "General Review").strip().lower())
            dq_counts[k] = dq_counts.get(k, 0) + 1
            b = _get_bucket(dq.course_id, dq.topic)
            b["actions"].update({"Practice difficult questions", "Generate focused quiz"})

        for (cid, t_low), cnt in dq_counts.items():
            b = buckets[(cid, t_low)]
            b["reasons"].append(f"{cnt} unmastered difficult question(s) saved for this topic")
            b["score"] += cnt * 3

        # 2. Low quiz/exam performance (< 75%)
        for topic_entry in progress["by_topic"]:
            if topic_entry["average_pct"] < 75.0:
                b = _get_bucket(None, topic_entry["topic"])
                b["reasons"].append(
                    f"Average score of {topic_entry['average_pct']:.1f}% across {topic_entry['attempts']} assessment attempt(s)"
                )
                b["actions"].update({"Review exam-focused summary", "Practice flashcards", "Retake topic quiz"})
                b["score"] += int((75.0 - topic_entry["average_pct"]) // 5) + 3

        # 3. Flashcards needing review
        for r in fc_rows:
            cid = r["course_id"]
            t_name = r["topic"] or "General Review"
            cnt = int(r["cnt"])
            b = _get_bucket(cid, t_name)
            status_label = r["mastery_status"]
            b["reasons"].append(f"{cnt} flashcard(s) currently marked '{status_label}'")
            b["actions"].add("Review flashcards")
            b["score"] += cnt * (2 if status_label == "difficult" else 1)

        recs = [
            RevisionRecommendation(
                course_id=b["course_id"],
                course_name=b["course_name"],
                topic=b["topic"],
                reason="; ".join(b["reasons"]) + ".",
                suggested_actions=sorted(b["actions"]),
                priority_score=b["score"],
            )
            for b in buckets.values()
            if b["reasons"]
        ]
        recs.sort(key=lambda r: r.priority_score, reverse=True)
        return recs

    # --- F6. Dashboard ---

    def get_dashboard_summary(self, user_id: str) -> dict[str, Any]:
        """Return real persisted metrics and recent activity for the student dashboard."""
        courses = self.materials.list_courses(user_id)
        docs = self.materials.list_documents(user_id)
        indexed_docs = [d for d in docs if d.status == STATUS_INDEXED]
        conversations = self.qa.list_conversations(user_id, include_archived=False)
        bookmarks = self.list_bookmarks(user_id)
        difficult_active = self.list_difficult_questions(user_id, include_mastered=False)
        difficult_all = self.list_difficult_questions(user_id, include_mastered=True)
        progress = self.get_learning_progress(user_id)
        plans = self.list_study_plans(user_id)
        recommendations = self.get_revision_recommendations(user_id)

        total_activities = sum(len(p.activities) for p in plans)
        completed_activities = sum(p.completed_count for p in plans)
        plan_progress_pct = round((completed_activities / total_activities) * 100.0, 1) if total_activities else 0.0

        with self.db.transaction() as conn:
            summary_rows = conn.execute(
                "SELECT id, title, created_at FROM study_summaries WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
                (user_id,),
            ).fetchall()
            note_rows = conn.execute(
                "SELECT id, title, created_at FROM saved_materials WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
                (user_id,),
            ).fetchall()
            fc_stats = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN mastery_status = 'known' THEN 1 ELSE 0 END) AS known,
                       SUM(CASE WHEN mastery_status = 'difficult' THEN 1 ELSE 0 END) AS difficult
                FROM flashcards WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        recent_activities: list[dict[str, str]] = []
        for att in progress["attempts"][-5:]:
            recent_activities.append(
                {
                    "type": "Practice Exam" if att["mode"] == "exam" else "Quiz",
                    "title": f"{att['topic']} — {att['percentage']:.1f}% ({att['score']:.1f}/{att['max_score']:.0f})",
                    "timestamp": att["created_at"],
                }
            )
        for s in summary_rows:
            recent_activities.append({"type": "Summary", "title": s["title"], "timestamp": s["created_at"]})
        for n in note_rows:
            recent_activities.append({"type": "Study Note", "title": n["title"], "timestamp": n["created_at"]})
        for c in conversations[:5]:
            recent_activities.append({"type": "Conversation", "title": c.title, "timestamp": c.updated_at})
        recent_activities.sort(key=lambda item: item["timestamp"], reverse=True)

        return {
            "total_courses": len(courses),
            "total_documents": len(docs),
            "indexed_documents": len(indexed_docs),
            "recent_conversations": conversations[:5],
            "total_conversations": len(conversations),
            "total_bookmarks": len(bookmarks),
            "active_difficult_questions": len(difficult_active),
            "total_difficult_questions": len(difficult_all),
            "flashcards": {
                "total": int(fc_stats["total"] or 0),
                "known": int(fc_stats["known"] or 0),
                "difficult": int(fc_stats["difficult"] or 0),
            },
            "progress": progress,
            "study_plans": plans,
            "study_plan_progress_pct": plan_progress_pct,
            "completed_plan_activities": completed_activities,
            "total_plan_activities": total_activities,
            "recent_activities": recent_activities[:8],
            "recommendations": recommendations[:6],
        }
