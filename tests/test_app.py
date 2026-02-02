"""
Basic tests for Movie AI Chatbot Flask app.
Run from project root: python -m pytest tests/ -v

Requires: pip install pytest
Optional: set PINECONE_API_KEY and GOOGLE_API_KEY (or dummy values) to run app tests.
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, WEB_DIR)


@pytest.fixture(scope="module")
def client():
    """Create test client; skip if app fails to load (e.g. missing API keys)."""
    try:
        os.chdir(WEB_DIR)
        from app import app as flask_app
        flask_app.config["TESTING"] = True
        return flask_app.test_client()
    except (ValueError, Exception) as e:
        pytest.skip(f"Cannot load app (missing .env?): {e}")


def test_health_endpoint(client):
    """GET /health returns 200 and { status: ok }."""
    r = client.get("/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data is not None and data.get("status") == "ok"


def test_home_serves_html(client):
    """GET / returns HTML with title."""
    r = client.get("/")
    assert r.status_code == 200
    assert b"Movie AI Chatbot" in r.data or b"movie" in r.data.lower()
