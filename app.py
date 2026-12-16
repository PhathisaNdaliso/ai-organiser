from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from flask import Flask, g, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "organiser.db"
SAMPLES_DIR = BASE_DIR / "samples"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def build_gemini_api_url(model: str) -> str:
    return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

VALID_PRIORITIES = {"high": "High", "medium": "Medium", "low": "Low"}
EMPTY_OWNER_TOKENS = {"", "none", "n/a", "na", "null", "unknown", "tbd", "unassigned"}
EMPTY_DATE_TOKENS = {"", "none", "n/a", "na", "null", "unknown", "tbd", "no due date"}

SAMPLE_LABELS = {
    "01_product_standup.txt": "Product Standup",
    "02_voice_note_transcript.txt": "Messy Voice Note",
    "03_client_onboarding_call.txt": "Client Kickoff Call",
}

EXTRACTION_PROMPT = """You are an assistant that turns messy meeting notes or voice-note transcripts into a concise summary and a structured list of concrete action items.

Rules:
1. Write a short summary (1-3 sentences) capturing the main topics and outcomes.
2. Extract every concrete action item or follow-up task mentioned in the notes. Ignore purely informational remarks that require no action.
3. For each action item:
   - "task": A clear, concise description of what needs to be done.
   - "owner": The person or team responsible. If no owner is clearly named or assigned, return "Unassigned".
   - "due_date": The explicit or relative due date/timeframe mentioned (for example "Today", "Thursday", "Next week", "Dec 20"). If no date or timeframe is mentioned, return "No due date".
   - "priority": Must be exactly one of "High", "Medium", or "Low", inferred from urgency, deadlines, or business impact.
4. Return valid JSON matching the requested schema.

Notes to process:
\"\"\"
{notes}
\"\"\"
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "action_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "task": {"type": "STRING"},
                    "owner": {"type": "STRING"},
                    "due_date": {"type": "STRING"},
                    "priority": {
                        "type": "STRING",
                        "enum": ["High", "Medium", "Low"],
                    },
                },
                "required": ["task", "owner", "due_date", "priority"],
            },
        },
    },
    "required": ["summary", "action_items"],
}


class GeminiAPIError(Exception):
    """Raised when calling or parsing the Gemini API fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_db(app: Flask) -> sqlite3.Connection:
    if "db" not in g:
        conn = sqlite3.connect(app.config["DATABASE"])
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def init_db(db_path: str | Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS action_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                note_id INTEGER NOT NULL,
                task TEXT NOT NULL,
                owner TEXT NOT NULL DEFAULT 'Unassigned',
                due_date TEXT NOT NULL DEFAULT 'No due date',
                priority TEXT NOT NULL DEFAULT 'Medium'
                    CHECK (priority IN ('High', 'Medium', 'Low')),
                done INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1)),
                created_at TEXT NOT NULL,
                FOREIGN KEY (note_id) REFERENCES notes (id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def normalize_extraction(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise GeminiAPIError("Gemini returned unexpected JSON structure (expected object).")

    summary = str(payload.get("summary") or "").strip()
    if not summary:
        summary = "Notes processed and action items extracted."

    raw_items = payload.get("action_items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        raise GeminiAPIError("Gemini returned invalid 'action_items' field (expected list).")

    normalized_items: list[dict[str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        task = str(item.get("task") or "").strip()
        if not task:
            continue

        raw_owner = str(item.get("owner") or "").strip()
        owner = "Unassigned" if raw_owner.lower() in EMPTY_OWNER_TOKENS else raw_owner

        raw_due_date = str(item.get("due_date") or "").strip()
        due_date = "No due date" if raw_due_date.lower() in EMPTY_DATE_TOKENS else raw_due_date

        raw_priority = str(item.get("priority") or "").strip().lower()
        priority = VALID_PRIORITIES.get(raw_priority, "Medium")

        normalized_items.append(
            {
                "task": task,
                "owner": owner,
                "due_date": due_date,
                "priority": priority,
            }
        )

    return {"summary": summary, "action_items": normalized_items}


def extract_text_from_gemini_response(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not candidates or not isinstance(candidates, list):
        raise GeminiAPIError("Gemini API returned no candidates.")

    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    text_chunks = [
        part["text"]
        for part in parts
        if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
    ]

    if not text_chunks:
        raise GeminiAPIError("Gemini API response did not contain any text content.")

    return "\n".join(text_chunks).strip()


def extract_notes_with_gemini(
    raw_notes: str,
    api_key: str | None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    if not api_key or api_key.strip() in {"", "your_gemini_api_key_here"}:
        raise GeminiAPIError(
            "GEMINI_API_KEY is missing. Add your free Gemini API key to .env and restart the server.",
            status_code=500,
        )

    body = {
        "contents": [
            {
                "parts": [
                    {
                        "text": EXTRACTION_PROMPT.format(notes=raw_notes.strip()),
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    try:
        response = requests.post(
            build_gemini_api_url(model),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key.strip(),
            },
            json=body,
            timeout=30,
        )
    except requests.Timeout as exc:
        raise GeminiAPIError("Gemini API request timed out. Please try again.", status_code=504) from exc
    except requests.RequestException as exc:
        raise GeminiAPIError(f"Could not reach Gemini API: {exc}", status_code=502) from exc

    if not response.ok:
        detail = f"HTTP {response.status_code}"
        try:
            err_json = response.json()
            err_msg = err_json.get("error", {}).get("message")
            if err_msg:
                detail = f"{detail}: {err_msg}"
        except ValueError:
            pass
        raise GeminiAPIError(f"Gemini API error ({detail}).", status_code=502)

    try:
        response_data = response.json()
    except ValueError as exc:
        raise GeminiAPIError("Gemini API returned non-JSON HTTP body.", status_code=502) from exc

    raw_text = extract_text_from_gemini_response(response_data)
    cleaned_json = strip_markdown_fences(raw_text)

    try:
        parsed = json.loads(cleaned_json)
    except json.JSONDecodeError as exc:
        raise GeminiAPIError(f"Failed to parse Gemini JSON output: {exc.msg}", status_code=502) from exc

    return normalize_extraction(parsed)


def row_to_item(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "note_id": row["note_id"],
        "task": row["task"],
        "owner": row["owner"],
        "due_date": row["due_date"],
        "priority": row["priority"],
        "done": bool(row["done"]),
        "created_at": row["created_at"],
    }


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    load_dotenv(BASE_DIR / ".env")

    app = Flask(__name__)
    app.config.from_mapping(
        DATABASE=str(DEFAULT_DB_PATH),
        SAMPLES_DIR=str(SAMPLES_DIR),
    )
    if test_config:
        app.config.update(test_config)

    init_db(app.config["DATABASE"])

    @app.teardown_appcontext
    def close_db(_error: BaseException | None) -> None:
        db = g.pop("db", None)
        if db is not None:
            db.close()

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/samples")
    def list_samples():
        samples_path = Path(app.config["SAMPLES_DIR"])
        samples: list[dict[str, str]] = []
        if samples_path.exists():
            for file_path in sorted(samples_path.glob("*.txt")):
                samples.append(
                    {
                        "id": file_path.stem,
                        "filename": file_path.name,
                        "label": SAMPLE_LABELS.get(
                            file_path.name,
                            file_path.stem.replace("_", " ").title(),
                        ),
                        "content": file_path.read_text(encoding="utf-8"),
                    }
                )
        return jsonify({"samples": samples})

    @app.get("/api/items")
    def list_items():
        filter_name = (request.args.get("filter") or "all").strip().lower()
        db = get_db(app)

        all_rows = db.execute(
            """
            SELECT id, note_id, task, owner, due_date, priority, done, created_at
            FROM action_items
            ORDER BY done ASC,
                     CASE priority
                         WHEN 'High' THEN 1
                         WHEN 'Medium' THEN 2
                         ELSE 3
                     END,
                     id DESC
            """
        ).fetchall()

        all_items = [row_to_item(row) for row in all_rows]
        counts = {
            "all": len(all_items),
            "pending": sum(1 for item in all_items if not item["done"]),
            "done": sum(1 for item in all_items if item["done"]),
            "high": sum(1 for item in all_items if item["priority"] == "High"),
        }

        if filter_name == "pending":
            filtered = [item for item in all_items if not item["done"]]
        elif filter_name == "done":
            filtered = [item for item in all_items if item["done"]]
        elif filter_name == "high":
            filtered = [item for item in all_items if item["priority"] == "High"]
        else:
            filtered = all_items

        return jsonify({"items": filtered, "counts": counts})

    @app.get("/api/notes")
    def list_notes():
        db = get_db(app)
        rows = db.execute(
            """
            SELECT n.id, n.raw_text, n.summary, n.created_at,
                   COUNT(a.id) AS item_count
            FROM notes n
            LEFT JOIN action_items a ON a.note_id = n.id
            GROUP BY n.id
            ORDER BY n.id DESC
            """
        ).fetchall()
        notes = [
            {
                "id": row["id"],
                "raw_text": row["raw_text"],
                "summary": row["summary"],
                "created_at": row["created_at"],
                "item_count": row["item_count"],
            }
            for row in rows
        ]
        return jsonify({"notes": notes})

    @app.post("/api/process")
    def process_notes():
        data = request.get_json(silent=True) or {}
        raw_notes = str(data.get("notes") or "").strip()
        if not raw_notes:
            return jsonify({"error": "Please paste some notes before processing."}), 400

        if "GEMINI_API_KEY" in app.config:
            api_key = app.config["GEMINI_API_KEY"]
        else:
            api_key = os.getenv("GEMINI_API_KEY")
        model = app.config.get("GEMINI_MODEL") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        try:
            extracted = extract_notes_with_gemini(raw_notes, api_key, model=model)
        except GeminiAPIError as exc:
            return jsonify({"error": exc.message}), exc.status_code

        now = utc_now_iso()
        db = get_db(app)
        cursor = db.execute(
            "INSERT INTO notes (raw_text, summary, created_at) VALUES (?, ?, ?)",
            (raw_notes, extracted["summary"], now),
        )
        note_id = cursor.lastrowid

        created_items: list[dict[str, Any]] = []
        for item in extracted["action_items"]:
            item_cursor = db.execute(
                """
                INSERT INTO action_items (note_id, task, owner, due_date, priority, done, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    note_id,
                    item["task"],
                    item["owner"],
                    item["due_date"],
                    item["priority"],
                    now,
                ),
            )
            created_items.append(
                {
                    "id": item_cursor.lastrowid,
                    "note_id": note_id,
                    "task": item["task"],
                    "owner": item["owner"],
                    "due_date": item["due_date"],
                    "priority": item["priority"],
                    "done": False,
                    "created_at": now,
                }
            )

        db.commit()

        return (
            jsonify(
                {
                    "note": {
                        "id": note_id,
                        "raw_text": raw_notes,
                        "summary": extracted["summary"],
                        "created_at": now,
                    },
                    "action_items": created_items,
                }
            ),
            201,
        )

    @app.patch("/api/items/<int:item_id>")
    def update_item(item_id: int):
        db = get_db(app)
        row = db.execute(
            "SELECT id, note_id, task, owner, due_date, priority, done, created_at FROM action_items WHERE id = ?",
            (item_id,),
        ).fetchone()
        if row is None:
            return jsonify({"error": "Action item not found."}), 404

        data = request.get_json(silent=True) or {}
        if "done" in data:
            new_done = 1 if bool(data["done"]) else 0
        else:
            new_done = 0 if row["done"] else 1

        db.execute("UPDATE action_items SET done = ? WHERE id = ?", (new_done, item_id))
        db.commit()

        updated = db.execute(
            "SELECT id, note_id, task, owner, due_date, priority, done, created_at FROM action_items WHERE id = ?",
            (item_id,),
        ).fetchone()
        return jsonify({"item": row_to_item(updated)})

    @app.delete("/api/items/<int:item_id>")
    def delete_item(item_id: int):
        db = get_db(app)
        cursor = db.execute("DELETE FROM action_items WHERE id = ?", (item_id,))
        db.commit()
        if cursor.rowcount == 0:
            return jsonify({"error": "Action item not found."}), 404
        return jsonify({"deleted": item_id})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, port=5000)
