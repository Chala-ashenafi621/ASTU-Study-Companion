# ASTU AI Assistant

**ASTU AI Assistant** is a modern, ChatGPT/Gemini-inspired conversational AI assistant and private RAG knowledge platform built with **Python**, **Streamlit**, **LlamaIndex**, **Google Gemini**, **ChromaDB**, and **SQLite**. It opens directly into a clean AI chat experience backed by an autonomous, tool-using LlamaIndex AI Agent capable of searching uploaded documents with page/slide citations, summarizing materials, generating practice quizzes, explaining concepts, and maintaining multi-turn conversational memory.

---

## AI Agent Architecture

The agent layer (`agent/`) orchestrates **LlamaIndex `FunctionAgent`** (with automatic `ReActAgent` fallback for non-function-calling LLMs) over the persistent **ChromaDB** vector store, **RAG pipeline**, **multi-format document loaders**, and **SQLite** conversation memory.

```mermaid
flowchart TD
    U["User Prompt (ASTU AI Assistant Chat)"] --> QA["QAService (services/qa.py)"]
    QA -->|"Load Session History"| DB["SQLite (conversations, messages, documents)"]
    QA -->|"Mode: Auto / Knowledge Base"| AG["StudyAgentService (LlamaIndex FunctionAgent)"]
    QA -->|"Mode: General AI"| GEN["GeminiProvider (Direct Chat)"]
    AG --> MEM["ChatMemoryBuffer (Session-Scoped Memory)"]
    AG --> LLM["GoogleGenAI (Gemini Reasoning & Tool Calling)"]
    LLM -->|"Selects & Invokes Tools"| TOOLS["StudyToolkit (5 LlamaIndex FunctionTools)"]
    TOOLS --> T1["search_study_materials(query)"]
    TOOLS --> T2["summarize_material(topic)"]
    TOOLS --> T3["generate_quiz(topic, count)"]
    TOOLS --> T4["explain_concept(topic)"]
    TOOLS --> T5["list_uploaded_documents()"]
    T1 --> RAG["RAG Retrieval & Hybrid Reranker (rag/pipeline.py)"]
    T2 --> RAG
    T3 --> RAG
    T4 --> RAG
    T5 --> MAT["MaterialService (services/materials.py)"]
    RAG --> CHROMA["Persistent ChromaDB (per-user vector store)"]
    AG -->|"Grounded Answer + Citations + Tool Activity"| UI["Streamlit Chat UI (components/chat.py)"]
```

---

## Technologies & Responsibilities

| Technology | Responsibility |
| --- | --- |
| **Python 3.11+** | Core application logic, agent tools, validation, and services |
| **LlamaIndex (`llama-index-core`)** | `FunctionAgent` / `ReActAgent` workflow orchestration, `FunctionTool` schemas, `ChatMemoryBuffer`, `VectorStoreIndex`, `SentenceSplitter` |
| **Google Gemini (`llama-index-llms-google-genai`, `llama-index-embeddings-google-genai`)** | Reasoning, native function calling, grounded synthesis, and embeddings (`gemini-3.5-flash-lite` / `gemini-embedding-001`) |
| **ChromaDB** | Persistent, user-isolated vector storage and similarity retrieval |
| **Streamlit** | ChatGPT/Gemini-inspired chat interface, Knowledge Base, Settings, live tool status, and citations |
| **SQLite (`storage/database.py`)** | Persistent user accounts, sessions, document metadata, courses, conversations, messages, quizzes, and progress |
| **Pytest & `streamlit.testing.v1`** | Automated unit, integration, regression, and UI verification |

---

## Agent Workflow & Decision-Making

1. **Intent Analysis:** When a user submits a message in **AI Agent (Auto + Tools)** or **Knowledge Base Only** mode, `StudyAgentService` builds a `FunctionAgent` equipped with the 5 study tools and a `ChatMemoryBuffer` seeded from the active conversation's history.
2. **Autonomous Tool Selection:** Gemini inspects the request, active conversation history, and each tool's schema/description to decide whether to answer directly (e.g., general coding/concepts) or call one or more tools.
3. **Tool Execution & Multi-Step Chaining:** LlamaIndex executes each selected `FunctionTool`, validates inputs, runs ChromaDB retrieval / summarization / quiz generation / explanation / document listing, and feeds tool outputs back to Gemini. For multi-step requests (e.g., *"Find the section about normalization, summarize it, and create five practice questions"*), the agent chains tools sequentially.
4. **Evidence Grounding & Citation Preservation:** Retrieved `SourceCitation` and `RetrievedChunk` objects are collected across all tool calls in `AgentToolContext`, ensuring filenames, page numbers, slide numbers, and section labels are preserved accurately without fabrication.
5. **Graceful Failure & Missing-Evidence Handling:** Empty knowledge bases, irrelevant search queries, invalid arguments, and API rate-limit/network errors are caught cleanly and communicated transparently without leaking API keys.
6. **Security Safeguards:** Uploaded documents are treated strictly as untrusted data (prompt-injection hardened). There is no arbitrary Python/shell code execution tool, and `user_id` / workspace scoping is bound in server-side closures so the LLM cannot access another user's files.

---

## Available Agent Tools (`agent/tools.py`)

| Tool Function | Parameters | Purpose |
| --- | --- | --- |
| `search_study_materials(query)` | `query: str` | Searches the user's ChromaDB index via hybrid vector + lexical reranking, returning ranked excerpts with filenames, page/slide/sheet numbers, course names, and relevance scores. |
| `summarize_material(topic)` | `topic: str = ""` | Retrieves relevant lecture chunks (or scoped sections) and generates a structured summary with definitions, key concepts, examples, and inline `[filename | location]` citations. |
| `generate_quiz(topic, count)` | `topic: str = ""`, `count: int = 5` | Retrieves grounded study material and generates `count` (1–20) practice questions (MCQ, True/False, Short Answer) with a **separate Answer Key & Explanations** section so students can attempt questions first. |
| `explain_concept(topic)` | `topic: str` | Retrieves relevant course excerpts and produces a clear, student-friendly step-by-step explanation with practical examples and preserved citations. |
| `list_uploaded_documents()` | *(none)* | Lists currently uploaded/indexed documents with file type, status, chunk count, page/slide counts, course, and topic metadata; handles empty knowledge bases gracefully. |

### How Tool Calling Works
- Every tool is wrapped with `llama_index.core.tools.FunctionTool.from_defaults(...)`, exposing validated Pydantic JSON schemas (`fn_schema`) and clear descriptions to Gemini's function-calling API (`GoogleGenAI`).
- User isolation (`user_id`, `course_id`, `document_ids`) is injected via `AgentToolContext` rather than LLM parameters.
- Workflow events (`ToolCall`, `ToolCallResult`) are streamed during execution to display live tool progress in Streamlit and persist a concise, user-safe **AI Agent Activity** summary (without exposing private internal chain-of-thought).

---

## RAG Integration & Supported File Formats

- **Shared Pipeline:** Agent tools call directly into the existing `rag/store.py`, `rag/pipeline.py`, and `services/materials.py` infrastructure — no duplicate vector database is created, and existing ChromaDB embeddings are reused automatically.
- **Supported Formats:** **PDF** (`.pdf`), **Word** (`.docx`), **PowerPoint** (`.pptx`), **Plain Text** (`.txt`), **Markdown** (`.md`), **CSV** (`.csv`), and **Excel** (`.xlsx`), with SHA-256 deduplication, archive/encryption validation, and per-user isolation.
- **Mode Distinction:**
  - **AI Agent (Auto + Tools):** Uses uploaded materials via tools whenever relevant and distinguishes uploaded-material evidence from general reasoning.
  - **Knowledge Base Only:** Enforces strict grounding in uploaded documents and returns *"I could not find this information in the uploaded materials."* when evidence is missing.
  - **General AI Chat:** Direct conversational AI without document tools.

---

## Conversational Memory

- **Session-Scoped `ChatMemoryBuffer`:** `StudyAgentService` maintains a LlamaIndex `ChatMemoryBuffer` (`token_limit=3500`) per `(user_id, conversation_id)`, populated via `_build_bounded_history` (retaining recent turns within a 6,500-character budget, preserving up to 2,800 characters for the most recent reply so multi-question quizzes and summaries stay intact for follow-ups).
- **Persistence & Isolation:** All conversations and messages are persisted in **SQLite**, isolated by `user_id` and `conversation_id`. Switching conversations or clicking **+ New Chat** never mixes contexts.
- **Restart Behavior & Limitations:** Because `ChatMemoryBuffer` rehydrates from SQLite on demand, conversational history **persists across browser refreshes and application restarts** for authenticated users. However, internal tool-call intermediate scratchpads are summarized rather than replayed verbatim after a restart, and history beyond the bounded window (`10` recent turns / `3,500` tokens) is trimmed to prevent excessive token usage.

---

## Project Structure

```text
astu-study-companion/
├── app.py                      # Streamlit entry point (auth gate + workspace router)
├── agent/
│   ├── __init__.py             # Agent public exports
│   ├── tools.py                # 5 grounded LlamaIndex FunctionTools & StudyToolkit
│   └── study_agent.py          # FunctionAgent/ReActAgent orchestrator & ChatMemoryBuffer
├── auth/
│   └── service.py              # Registration, bcrypt auth, sessions, quotas & admin
├── config/
│   ├── settings.py             # Env, .env, and st.secrets configuration loader
│   └── prompts.py              # Agent system prompts & grounded RAG/tool templates
├── rag/
│   ├── loaders.py              # Multi-format document readers & metadata normalizer
│   ├── models.py               # Gemini LLM/agent/embedding clients & SentenceSplitter
│   ├── providers.py            # Extensible AIProvider / GeminiProvider & registry
│   ├── store.py                # Persistent ChromaDB store & incremental upsert/delete
│   └── pipeline.py             # Metadata filtering, hybrid reranking & compression
├── services/
│   ├── materials.py            # User-isolated courses, document CRUD & Chroma sync
│   ├── qa.py                   # Agent/RAG/General chat coordinator & persistence
│   ├── study_tools.py          # Summaries, Quizzes, Flashcards, Exams & Study Notes
│   └── learning.py             # Bookmarks, Difficult Questions, Progress & Dashboard
├── components/
│   ├── styles.py               # ChatGPT/Gemini-inspired CSS, light/dark modes & branding
│   ├── sidebar.py              # New Chat, conversation history, knowledge scope & settings
│   ├── chat.py                 # Main chat UI, attachments, live tool status & citations
│   └── ...                     # Auth, Knowledge Base (materials), Settings (account), Admin
├── storage/
│   └── database.py             # SQLite schema & thread-safe transaction manager
├── utils/                      # File validation, caching, export (.md/.pdf), errors, logging
├── evaluate.py                 # Offline/live retrieval evaluation runner
└── tests/                      # Automated pytest suite (including tests/test_ai_agent.py)
```

---

## Installation & Environment Configuration

1. **Create and activate a virtual environment (Python 3.11+):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key
   ```
   Optional overrides in `.env`:
   - `GEMINI_MODEL` (default: `gemini-3.5-flash-lite`)
   - `GEMINI_EMBED_MODEL` (default: `gemini-embedding-001`)
   - `CHUNK_SIZE` (default: `512`), `CHUNK_OVERLAP` (default: `50`), `SIMILARITY_TOP_K` (default: `4`)
   - `CHROMA_PERSIST_DIR` (default: `./chroma_db`), `DATABASE_PATH` (default: `./data/astu_companion.db`)
   - Note: `.env` is listed in `.gitignore` and must never be committed.

---

## Running Locally & Testing

### Run the Streamlit App
```bash
.venv/bin/streamlit run app.py
```
Then open the URL shown in your terminal (typically `http://localhost:8501`), register or sign in, and start chatting directly in **ASTU AI Assistant** — attach files straight in the message composer or manage indexed documents in **Knowledge Base**.

### Run Automated Tests
```bash
# Run the complete pytest suite (mocked LLMs + local hashing embeddings; no paid API calls required)
.venv/bin/pytest -v tests

# Run only the AI Agent test suite
.venv/bin/pytest -v tests/test_ai_agent.py

# Run offline retrieval evaluation
.venv/bin/python evaluate.py --offline --top-k 4 --chunk-size 80 --chunk-overlap 15
```

---

## Practical Demonstration Guide (Prompts A–E)

Upload a sample Database Systems lecture note (covering Normalization `1NF`/`2NF`/`3NF` and Database Transactions/`ACID` properties) via the chat attachment button or **Knowledge Base**, keep **Assistant mode** on **AI Agent (Auto + Tools)**, and try these prompts directly in chat:

1. **Demonstration A — Retrieval & Explanation:**
   - Prompt: `"Search my Database Systems notes and explain normalization."`
   - Expected: The agent calls `search_study_materials` / `explain_concept`, shows the executed tools in **AI Agent Activity**, and returns a grounded explanation with clickable source citations.
2. **Demonstration B — Summary:**
   - Prompt: `"Summarize the chapter about database transactions."`
   - Expected: The agent invokes `summarize_material`, returning a structured summary with definitions, examples, and citations.
3. **Demonstration C — Quiz Generation:**
   - Prompt: `"Create five practice questions from my uploaded notes."`
   - Expected: The agent invokes `generate_quiz`, outputting 5 questions first followed by a separate **Answer Key & Explanations** section.
4. **Demonstration D — Conversational Memory:**
   - Prompt: `"Explain question three with another example."`
   - Expected: The agent resolves Question 3 from the active session's `ChatMemoryBuffer` and provides a fresh explanation and example.
5. **Demonstration E — Multi-Step Agent Task:**
   - Prompt: `"Find the section about normalization, summarize it, and create five practice questions."`
   - Expected: The agent chains `search_study_materials` → `summarize_material` → `generate_quiz` in one turn and displays all tool calls, reasoning summary, and citations.

### Additional Example Prompts
- `"What study documents do I currently have uploaded?"` *(triggers `list_uploaded_documents`)*
- `"Make five questions from that summary."` *(follow-up using conversational memory + `generate_quiz`)*
- `"Explain that again in simpler terms."` *(follow-up clarification)*

---

## Limitations & Future Improvements

- **Live API Dependency:** Full autonomous tool selection in production requires a valid `GOOGLE_API_KEY` and network access to the Gemini API; automated tests run offline using `ScriptedAgentLLM` (`FunctionCallingLLM` mock) and `LocalHashingEmbedding`.
- **Bounded Memory Window:** Conversational memory keeps up to 10 recent turns (`token_limit=3500`) to control latency and cost; very old turns in long sessions fall out of active memory.
- **Future Enhancements:** Add persistent quiz saving directly from agent tool outputs into the `quizzes` table, support asynchronous streaming of Gemini tool-call tokens once `astream_chat` adds retry parity, and expand evaluation benchmarks for multi-hop agent trajectories.
