from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
import requests

import app as app_module


@pytest.fixture()
def client(tmp_path):
    db_path = tmp_path / "test_organiser.db"
    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "DATABASE": str(db_path),
            "GEMINI_API_KEY": "test-fake-key",
        }
    )
    with flask_app.test_client() as test_client:
        yield test_client


def make_gemini_response(payload: dict | str, status_code: int = 200, include_thought: bool = False):
    mock_resp = Mock()
    mock_resp.status_code = status_code
    mock_resp.ok = 200 <= status_code < 300

    if not mock_resp.ok:
        mock_resp.json.return_value = payload if isinstance(payload, dict) else {"error": {"message": str(payload)}}
        return mock_resp

    text_content = payload if isinstance(payload, str) else json.dumps(payload)
    parts = []
    if include_thought:
        parts.append({"thought": True, "text": "Internal reasoning..."})
    parts.append({"text": text_content})

    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": parts,
                }
            }
        ]
    }
    return mock_resp


def test_index_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI Organiser" in resp.data
    assert b"Process Notes" in resp.data


def test_samples_endpoint_returns_three_txt_files(client):
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    data = resp.get_json()
    samples = data["samples"]
    assert len(samples) == 3
    filenames = [s["filename"] for s in samples]
    assert "01_product_standup.txt" in filenames
    assert "02_voice_note_transcript.txt" in filenames
    assert "03_client_onboarding_call.txt" in filenames
    assert all(s["content"].strip() for s in samples)


def test_process_empty_notes_returns_400(client):
    resp = client.post("/api/process", json={"notes": "   "})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_process_missing_api_key_returns_500(tmp_path):
    flask_app = app_module.create_app(
        {
            "TESTING": True,
            "DATABASE": str(tmp_path / "no_key.db"),
            "GEMINI_API_KEY": "",
        }
    )
    with flask_app.test_client() as c:
        resp = c.post("/api/process", json={"notes": "Some quick meeting note."})
        assert resp.status_code == 500
        assert "GEMINI_API_KEY" in resp.get_json()["error"]


def test_process_notes_normalizes_defaults_and_persists(client, monkeypatch):
    gemini_payload = {
        "summary": "Ops sync covered SSL renewal and next-week warehouse follow-up.",
        "action_items": [
            {
                "task": "Renew legacy portal SSL certificate",
                "owner": None,
                "due_date": "",
                "priority": "high",
            },
            {
                "task": "Follow up with warehouse vendor on delayed invoices",
                "owner": "N/A",
                "due_date": "Next week",
                "priority": "UNKNOWN",
            },
            {
                "task": "Share Q4 budget spreadsheet",
                "owner": "Jordan",
                "due_date": "null",
                "priority": "Low",
            },
        ],
    }
    fenced = f"```json\n{json.dumps(gemini_payload)}\n```"
    mock_post = Mock(return_value=make_gemini_response(fenced, include_thought=True))
    monkeypatch.setattr(app_module.requests, "post", mock_post)

    resp = client.post("/api/process", json={"notes": "uh renew ssl urgently, follow up next week"})
    assert resp.status_code == 201
    data = resp.get_json()

    assert data["note"]["summary"] == gemini_payload["summary"]
    items = data["action_items"]
    assert len(items) == 3

    assert items[0]["owner"] == "Unassigned"
    assert items[0]["due_date"] == "No due date"
    assert items[0]["priority"] == "High"

    assert items[1]["owner"] == "Unassigned"
    assert items[1]["due_date"] == "Next week"
    assert items[1]["priority"] == "Medium"

    assert items[2]["owner"] == "Jordan"
    assert items[2]["due_date"] == "No due date"
    assert items[2]["priority"] == "Low"

    # Verify persistence across notes and items endpoints
    notes_resp = client.get("/api/notes")
    assert notes_resp.status_code == 200
    assert len(notes_resp.get_json()["notes"]) == 1

    items_resp = client.get("/api/items")
    assert items_resp.status_code == 200
    assert items_resp.get_json()["counts"] == {"all": 3, "pending": 3, "done": 0, "high": 1}


def test_filters_toggle_done_and_delete(client, monkeypatch):
    gemini_payload = {
        "summary": "Standup tasks.",
        "action_items": [
            {"task": "Fix Safari checkout bug", "owner": "Maya", "due_date": "Today", "priority": "High"},
            {"task": "Clean old feature flags", "owner": "Unassigned", "due_date": "No due date", "priority": "Low"},
        ],
    }
    monkeypatch.setattr(
        app_module.requests,
        "post",
        Mock(return_value=make_gemini_response(gemini_payload)),
    )

    create_resp = client.post("/api/process", json={"notes": "Maya fix bug today; clean flags later."})
    items = create_resp.get_json()["action_items"]
    high_id = items[0]["id"]
    low_id = items[1]["id"]

    # Mark high priority item done
    patch_resp = client.patch(f"/api/items/{high_id}", json={"done": True})
    assert patch_resp.status_code == 200
    assert patch_resp.get_json()["item"]["done"] is True

    # Check filters
    pending = client.get("/api/items?filter=pending").get_json()
    assert len(pending["items"]) == 1
    assert pending["items"][0]["id"] == low_id

    done = client.get("/api/items?filter=done").get_json()
    assert len(done["items"]) == 1
    assert done["items"][0]["id"] == high_id

    high = client.get("/api/items?filter=high").get_json()
    assert len(high["items"]) == 1
    assert high["items"][0]["id"] == high_id

    # Delete low priority item
    del_resp = client.delete(f"/api/items/{low_id}")
    assert del_resp.status_code == 200
    assert del_resp.get_json()["deleted"] == low_id

    all_after = client.get("/api/items?filter=all").get_json()
    assert all_after["counts"] == {"all": 1, "pending": 0, "done": 1, "high": 1}

    # Missing IDs return 404
    assert client.patch("/api/items/9999", json={"done": True}).status_code == 404
    assert client.delete("/api/items/9999").status_code == 404


def test_gemini_http_error_and_timeout(client, monkeypatch):
    monkeypatch.setattr(
        app_module.requests,
        "post",
        Mock(return_value=make_gemini_response({"error": {"message": "Quota exceeded"}}, status_code=429)),
    )
    resp = client.post("/api/process", json={"notes": "Some meeting note"})
    assert resp.status_code == 502
    assert "Quota exceeded" in resp.get_json()["error"]

    monkeypatch.setattr(
        app_module.requests,
        "post",
        Mock(side_effect=requests.Timeout("timed out")),
    )
    timeout_resp = client.post("/api/process", json={"notes": "Some meeting note"})
    assert timeout_resp.status_code == 504
