import time
from collections import Counter

from fastapi.testclient import TestClient

from darwinwrite.benchmark import brief_rows, wilson_interval
from darwinwrite.web import app


def test_studio_full_baseball_run_and_session_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("DARWINWRITE_DATA", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(app) as browser:
        assert browser.get("/").status_code == 200
        started = browser.post("/demo", follow_redirects=False)
        assert started.status_code == 303
        url = started.headers["location"]
        for _ in range(60):
            report = browser.get(url + "/report")
            if report.is_success:
                break
            time.sleep(0.025)
        assert report.is_success
        result = report.json()
        assert result["winner_id"]
        assert result["stop_reason"] == "short_input"
        rendered = browser.get(url)
        assert rendered.is_success
        assert "Fidelity review" in rendered.text and "only the time" in rendered.text
        assert browser.get(url + "/download").text == result["text"]
        cookie = browser.cookies.get("darwinwrite_session")
        browser.cookies.clear()
        assert browser.get(url).status_code == 404
        browser.cookies.set("darwinwrite_session", cookie)
        assert browser.post(url + "/delete", follow_redirects=False).status_code == 303
        assert browser.get(url).status_code == 404


def test_upload_validation_and_model_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("DARWINWRITE_DATA", str(tmp_path))
    with TestClient(app) as browser:
        r = browser.post("/runs", files={"file": ("doc.pdf", b"content")})
        assert r.status_code == 422 and "Upload a .txt or .md" in r.text
        r = browser.post("/runs", files={"file": ("doc.md", b"\xff")})
        assert r.status_code == 422 and "not valid UTF-8" in r.text
        r = browser.post("/runs", files={"file": ("doc.md", b"# Heading\n\nParagraph")})
        assert r.status_code == 422 and "Allow hosted processing" in r.text


def test_brief_generator_diversity_and_separation():
    rows = list(brief_rows())
    assert Counter(r["split"] for r in rows) == {"development": 480, "calibration": 360, "locked": 360}
    assert len({(r["topic"], r["genre"], r["band"], r["template_family"]) for r in rows}) == 1200
    assert len({r["topic"] for r in rows}) == 12
    assert len({r["generator"] for r in rows if r["split"] == "locked"} -
               {r["generator"] for r in rows if r["split"] != "locked"}) == 2
    assert wilson_interval(0, 100)[1] < 0.05
