# AI Organiser

A lightweight Python + Flask + SQLite web application that turns messy meeting notes and voice-note transcripts into a concise summary and a structured, persistent action-item dashboard powered by the Google Gemini REST API.

## (a) How to Run It Locally

1. **Clone the repository and enter the folder:**
   ```bash
   git clone https://github.com/PhathisaNdaliso/ai-organiser.git
   cd ai-organiser
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your free Gemini API key:**
   Copy `.env.example` to `.env` and paste your key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```bash
   cp .env.example .env
   ```
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```

5. **Run the unit tests:**
   ```bash
   pytest
   ```

6. **Start the app:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser. Use the quick-load sample buttons or paste your own notes and click **Process Notes**.

## (b) Design Decisions and Why

- **Flask + raw `requests` instead of heavy SDKs or ORMs:** Calling the Gemini REST endpoint directly with `requests` keeps dependencies minimal (`Flask`, `python-dotenv`, `requests`, `pytest`), makes HTTP status codes and timeouts transparent, and avoids hiding API behavior behind abstraction layers.
- **SQLite (`organiser.db`) with normalized `notes` and `action_items` tables:** Using a single-file SQLite database requires zero setup while persisting both raw notes/summaries and extracted action items across restarts. Foreign keys link every task back to its source note.
- **Structured JSON output + defensive normalization:** The request asks Gemini for `application/json` with an explicit `responseSchema`, and the backend still strips optional markdown fences, skips `thought` parts, and normalizes missing/null/`"N/A"` owners to `"Unassigned"`, missing dates to `"No due date"`, and unexpected priorities to `"Medium"`.
- **Configurable Gemini model (`GEMINI_MODEL`):** Defaults to `gemini-3.5-flash-lite` (active free-tier model) and can be overridden via `.env` without changing source code.
- **Single-page HTML/CSS/JS frontend (`templates/index.html`):** Avoiding a separate frontend build pipeline keeps the project easy to inspect, run, and test while supporting live filtering (`All`, `Pending`, `Done`, `High Priority`), completion checkboxes, item removal, and sample note loading.
- **Security hygiene:** `GEMINI_API_KEY` is read from `.env` via `python-dotenv`, sent via the `x-goog-api-key` request header rather than URL query parameters, and excluded via `.gitignore` alongside `*.db` and `.venv/`.

## (c) How I Used AI to Build It

- Used AI pair-programming to scaffold the Flask application factory (`create_app`), SQLite schema initialization, REST endpoints, single-page UI (`templates/index.html`), 3 realistic sample note sets (`samples/`), and the `pytest` suite (`test_app.py`).
- Reviewed every generated API contract, edge case, and UI interaction—mocking `requests.post` in `test_app.py` before verifying end-to-end behaviour against the live Gemini API.

## (d) One Real Place the AI Got It Wrong During Build/Testing (and What I Did About It)

When scaffolding `app.py`, the AI hardcoded `gemini-2.5-flash` in the Gemini REST endpoint URL. Because `test_app.py` mocked `requests.post`, all 7 unit tests passed—hiding the problem until live testing.

When I started `python app.py` and tested the first sample note (`01_product_standup.txt`) against the real Gemini API, `POST /api/process` failed with **HTTP 404**:

> `This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements.`

**What I did about it:**
1. Queried the live `/v1beta/models` endpoint using the API key to inspect which `generateContent` models were actually enabled.
2. Updated `app.py` to default to `gemini-3.5-flash-lite` and added `GEMINI_MODEL` environment-variable configuration so model updates never require a code change.
3. Re-ran live end-to-end tests against all 3 sample note files (`01_product_standup.txt`, `02_voice_note_transcript.txt`, and `03_client_onboarding_call.txt`), confirming all 3 returned HTTP 201 with 14 total structured action items saved to `organiser.db`.

## (e) What I Would Improve with More Time

- **Inline editing of extracted tasks:** Allow editing a task's text, owner, due date, or priority directly in the dashboard if Gemini misreads a name or deadline.
- **Note deletion & search:** Add keyword search across notes/tasks and a button to delete archived notes (cascading or detaching their items).
- **Date parsing & sorting:** Parse relative dates like `"next week"` or `"Thursday"` into ISO calendar dates relative to the note's creation date so items can be sorted chronologically and flagged when overdue.
- **Authentication & multi-user support:** Add user accounts or workspaces if deployed beyond local single-user use.
