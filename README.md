# ASTU Study Companion

A full conversational AI assistant and grounded academic workspace built with **Streamlit**, **LlamaIndex**, **ChromaDB**, **SQLite**, **Altair**, and **Google Gemini** (`gemini-3.5-flash-lite` + `gemini-embedding-001`). Students can ask general knowledge or coding questions without uploading files, attach documents directly in chat, switch between **Auto**, **General AI**, and **Study Materials** modes, stream responses with stop/regenerate/edit/retry controls, generate study tools, and manage personalized learning progress.

## Key Capabilities

### 1. Full Conversational AI & Chat Controls
- **Three Assistant Modes:** **Auto (Smart)** uses uploaded/attached materials when present and general AI when no materials are selected; **General AI** handles conceptual, reasoning, writing, and code debugging/generation queries without requiring documents; **Study Materials Only** enforces strict document-grounded answers with citations.
- **Provider Abstraction (`rag/providers.py`):** Decouples `AIProvider` (`GeminiProvider` + `ProviderRegistry`) from UI/services with client reuse, timeouts, retries, rate-limit handling, and streaming.
- **Streaming & Message Controls:** Real Gemini token streaming (`st.write_stream`), cooperative **Stop Generating** saving partial responses, **Regenerate**, **Edit & Resend** (pruning downstream turns), **Retry Failed**, one-click **Copy**, duplicate-request prevention (`request_id`), prompt-injection guards, and auto-generated conversation titles.
- **Chat Attachments & Integrated Tools:** Attach files directly in `st.chat_input` or stage/preview/remove attachments before sending; run integrated tools (*Summarize*, *Explain*, *Rewrite*, *Examples*, *Quiz*, *Flashcards*, *Analyze*, *Key Concepts*, *Study Notes*, *Explain Code*, *Debug Code*) inside chat.

### A–C. Accounts, Study Materials & Grounded Q&A
- **User & Account Management:** Registration, bcrypt password hashing (SHA-256 pre-hashed), hashed session tokens with TTL, single-use expiring password resets (SMTP or restricted local outbox `data/.mail_outbox/`), profile/preference updates, and isolated per-user file & ChromaDB workspaces.
- **Multi-Format Study Materials:** Simultaneous upload for **PDF**, **DOCX**, **PPTX**, **TXT**, **MD**, **CSV**, and **XLSX** (including WPS Office vendor MIME types), with archive/Zip-Slip/OLE2/encryption checks, courses/subject/semester/topic organization, processing states (`Uploaded`, `Processing`, `Indexed`, `Failed`), SHA-256 deduplication, intentional reprocessing, preview, download, rename, replace, and deletion with vector removal.
- **Intelligent Grounded Q&A:** Hybrid vector + lexical reranking, course/document filtering, balanced multi-document comparison, 4 answer styles (*Simple*, *Detailed*, *Exam-focused*, *Step-by-step*), clickable citations with Source Inspector, follow-up query contextualization, and strict refusal when context is insufficient.

### D. AI Study Tools
- **D1. AI Summaries:** Whole-document, chapter, section, or selected-text summaries in *Concise*, *Detailed*, and *Exam-focused* styles with preserved citations and save/export support.
- **D2. AI Quiz Generation:** Grounded MCQ, True/False, and Short-Answer quizzes configurable by course, document, topic, difficulty, and question count, with auto-grading and explanations.
- **D3. Flashcards:** Auto-generated and manually created Q&A flashcards with interactive revision deck and *Known* / *Learning* / *Difficult* mastery tracking by course and topic.
- **D4. Practice Exams:** Multi-document practice exams with configurable question types, difficulty, optional countdown timer, automatic grading, detailed feedback, and attempt history.
- **D5. Learning Explanations:** *Beginner*, *Intermediate*, and *Advanced* grounded explanations with step-by-step breakdowns, examples/analogies, and follow-up Q&A.
- **D6. Structured Study Notes:** Chapter/topic notes highlighting key definitions, formulas, and concepts with inline editing, saving, and Markdown/PDF export.

### E. ChatGPT-Style Persistent Chat & Conversation Management
- **Grouped Sidebar History:** Persistent conversations grouped by **Today**, **Yesterday**, **Previous 7 Days**, and **Older**, with highlighted active selection, collapsible sidebar, and clean draft **+ New Chat** behavior (persisting once meaningful content is sent).
- **Reopen, Continue & Search:** Click any past conversation to restore its full ordered message history, citations, and bounded context across refreshes, restarts, and logout/login; search across titles, user messages, and assistant replies.
- **Organization, Export & Feedback:** Rename, archive/unarchive, delete with confirmation, export answers/summaries/notes as **Markdown (`.md`)** or **PDF (`.pdf`)**, and submit private helpful/unhelpful feedback.

### F. Personalized Learning & Progress
- **Bookmarks & Difficult Questions:** Save, organize, edit, and practice bookmarked AI responses and difficult questions (with mastery toggle).
- **Progress, Study Plans & Recommendations:** Visual score trends and topic breakdowns (Altair charts), goal-based study plans with activity checklists and target dates, data-driven revision recommendations, and a real-time Learning Dashboard.

### G. Administration & Security
- **Role-Based Admin Console:** Bootstrap administrator via `ADMIN_EMAIL` in `.env`, user activation/suspension/role management with anti-privilege-escalation and last-admin guards, privacy-safe system health & error monitoring, and sanitized audit logs.
- **Usage Quotas & Data Privacy:** Configurable storage (`MAX_USER_STORAGE_MB`), document count (`MAX_USER_DOCUMENTS`), and hourly AI request limits (`MAX_AI_CALLS_PER_HOUR`), plus self-service permanent account deletion purging user files, vectors, and records with anonymized audit retention.

## Project Structure

```text
astu-study-companion/
├── app.py                      # Streamlit entry point (auth gate + workspace router)
├── evaluate.py                 # Retrieval quality evaluation runner
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .streamlit/config.toml      # Streamlit server settings
├── auth/
│   └── service.py              # Registration, bcrypt auth, sessions, quotas, admin & audit logs
├── storage/
│   └── database.py             # SQLite schema, migrations & thread-safe transaction manager
├── services/
│   ├── materials.py            # User-isolated courses, document CRUD, quotas & Chroma sync
│   ├── qa.py                   # User-scoped Q&A, conversation search/archive & feedback
│   ├── study_tools.py          # AI Summaries, Quizzes, Flashcards, Exams, Explanations & Notes
│   └── learning.py             # Bookmarks, Difficult Questions, Progress, Plans, Recommendations & Dashboard
├── config/
│   ├── settings.py             # Env, .env, and st.secrets loader
│   └── prompts.py              # Grounded prompts for Q&A, summaries, quizzes, flashcards & notes
├── rag/
│   ├── loaders.py              # Multi-format document readers & metadata normalizer
│   ├── models.py               # Gemini LLM, embeddings, token tracking & SentenceSplitter
│   ├── providers.py            # Extensible AIProvider / GeminiProvider & ProviderRegistry
│   ├── store.py                # Persistent ChromaDB store & incremental upsert/delete
│   └── pipeline.py             # Metadata filtering, hybrid reranking, compression & streaming
├── components/
│   ├── styles.py               # Responsive theme-adaptive styles & header
│   ├── auth.py                 # Sign in, create account, and password reset forms
│   ├── sidebar.py              # Navigation, conversation search/archive & RAG scope controls
│   ├── dashboard.py            # Learning dashboard metrics, charts & recommendations
│   ├── materials.py            # Course organizer, multi-upload progress & document actions
│   ├── study_tools.py          # Summaries, Quizzes, Flashcards, Exams, Explanations & Notes UI
│   ├── learning.py             # Bookmarks, Difficult Questions, Progress, Plans & Recommendations UI
│   ├── chat.py                 # Multi-turn Q&A, citations, feedback, bookmarks & export
│   ├── account.py              # Profile, password change, usage metrics & account deletion
│   └── admin.py                # User management, system health & audit logs UI
├── utils/
│   ├── file_utils.py           # Filename, MIME, signature, OOXML, size & SHA-256 validation
│   ├── cache_utils.py          # Extracted text cache, TTL response cache & per-user invalidation
│   ├── export_utils.py         # Markdown and pure-Python multi-page PDF exporter
│   ├── error_utils.py          # Domain errors, retry backoff & API-key-redacting formatter
│   └── logging_utils.py        # Structured logging configuration
├── data/                       # Runtime SQLite DB & per-user uploads (gitignored)
├── eval/                       # Sample 4-page PDF, 12-question eval dataset, report
└── tests/                      # Automated pytest suite
```

## Setup & Running Locally

1. **Create and activate a virtual environment** (Python 3.11+):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Set `GOOGLE_API_KEY` in `.env`. Optionally set `ADMIN_EMAIL` to designate the initial administrator email before registering that account, plus `MAX_USER_STORAGE_MB`, `MAX_USER_DOCUMENTS`, `MAX_AI_CALLS_PER_HOUR`, and `SMTP_*` variables. Never commit `.env`.
3. **Launch the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
4. Register an account under **Create Account**, upload study files under **Study Materials**, explore **Study Tools**, chat in **Study Chat**, and track mastery in **Dashboard** and **Bookmarks & Progress**.

## Running Tests & Evaluation

```bash
# Run the full pytest suite
.venv/bin/pytest -v tests

# Run offline retrieval evaluation
.venv/bin/python evaluate.py --offline --top-k 4 --chunk-size 80 --chunk-overlap 15
```
