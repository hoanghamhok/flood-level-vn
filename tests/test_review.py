"""Test trang duyệt nhãn trên một bản sao, không đụng tới file nhãn thật."""
import pytest
from fastapi.testclient import TestClient

from floodlevel.review import create_app, read_rows

CSV = """file,kind,x1,y1,x2,y2,level,labeler
a.jpg,ô tô,1,2,3,4,2,claude-draft
b.jpg,xe máy,5,6,7,8,1,claude-draft
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "labels.csv").write_text(CSV, encoding="utf-8")
    return tmp_path


def test_review_is_saved_and_draft_is_kept(folder):
    client = TestClient(create_app(folder))
    assert [r["review"] for r in client.get("/items").json()] == ["", ""]
    assert client.put("/items/1", json={"review": "3"}).json()["review"] == "3"
    assert client.put("/items/0", json={"review": "skip"}).status_code == 200
    rows = read_rows(folder / "labels.csv")
    assert [(r["kind"], r["level"], r["review"]) for r in rows] == [("ô tô", "2", "skip"), ("xe máy", "1", "3")]
    client.put("/items/1", json={"review": ""})
    assert read_rows(folder / "labels.csv")[1]["review"] == ""


def test_bad_input_changes_nothing(folder):
    client = TestClient(create_app(folder))
    assert client.put("/items/0", json={"review": "9"}).status_code == 422
    assert client.put("/items/2", json={"review": "1"}).status_code == 404
    assert client.put("/items/-1", json={"review": "1"}).status_code == 404
    assert (folder / "labels.csv").read_text(encoding="utf-8") == CSV


def test_page_opens(folder):
    assert "Duyệt nhãn" in TestClient(create_app(folder)).get("/").text
