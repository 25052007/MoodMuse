"""API endpoint tests using FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from src.database import MoodMuseDB
from src.recommender import MoodMuseEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("api_db") / "api_test.db"
    test_db = MoodMuseDB(db_file)
    app_main.engine = MoodMuseEngine(db=test_db, enable_artwork_network=False, load_model=True)
    return TestClient(app_main.app)


def test_health_and_facets(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["movies"]["available"] is True
    assert data["movies"]["count"] > 9000
    assert data["embedding_dim"] == 384

    rf = client.get("/api/facets")
    assert rf.status_code == 200
    assert "Drama" in rf.json()["genres"]


def test_search_validation_and_flow(client):
    bad = client.post("/api/search", json={"query": ""})
    assert bad.status_code == 422

    bad_year = client.post("/api/search", json={"query": "love", "min_year": 2020, "max_year": 1990})
    assert bad_year.status_code == 400

    ok = client.post("/api/search", json={"query": "Something peaceful but melancholic", "top_k": 5})
    assert ok.status_code == 200
    body = ok.json()
    assert len(body["movies"]) == 5
    assert "why_match" in body["movies"][0]

    # Verify search history recorded
    hist = client.get("/api/history").json()["history"]
    assert len(hist) >= 1
    assert hist[0]["query"] == "Something peaceful but melancholic"


def test_interactions_lifecycle(client):
    m = client.post("/api/search/movies", json={"query": "ambition", "top_k": 1, "record_history": False}).json()["items"][0]
    r_add = client.post("/api/interactions", json={"item_type": "movie", "item_id": m["id"], "action": "save"})
    assert r_add.status_code == 200
    assert "save" in r_add.json()["user_actions"]

    lib = client.get("/api/library?action=save").json()
    assert any(it["id"] == m["id"] for it in lib["items"])

    r_del = client.delete(f"/api/interactions/movie/{m['id']}/save")
    assert r_del.status_code == 200
    assert "save" not in r_del.json()["user_actions"]


def test_collections_and_similar(client):
    cols = client.get("/api/collections").json()["collections"]
    assert len(cols) >= 6
    detail = client.get(f"/api/collections/{cols[0]['slug']}?limit=4")
    assert detail.status_code == 200
    assert len(detail.json()["movies"]) == 4

    mid = detail.json()["movies"][0]["id"]
    sim = client.get(f"/api/similar/movie/{mid}?top_k=4")
    assert sim.status_code == 200
    assert len(sim.json()["items"]) == 4

    missing = client.get("/api/items/movie/999999999")
    assert missing.status_code == 404
