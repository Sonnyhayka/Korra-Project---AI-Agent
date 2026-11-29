import pytest
from tools import database

@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("KORRA_DB_PATH", str(tmp_path / "test.db"))
    database._INITIALIZED.clear()
    database.initialize_database()
    database.seed_sample_data()
    return database

def test_seed_loads_students(db):
    out = db.query_student_info.invoke({"search_term": "Alice"})
    assert "Alice Johnson" in out
    assert "S001" in out

def test_course_catalog_search(db):
    out = db.query_course_catalog.invoke({"search_term": "COMPE475"})
    assert "Microprocessors" in out

def test_enrollments(db):
    out = db.get_student_enrollments.invoke({"student_id": "S001"})
    assert "COMPE475" in out

def test_store_and_retrieve_conversation(db):
    db.store_conversation.invoke({"session_id": "s1", "role": "user", "content": "hello"})
    out = db.retrieve_conversation_history.invoke({"session_id": "s1"})
    assert "hello" in out

def test_list_sessions(db):
    db.store_conversation.invoke({"session_id": "s2", "role": "user", "content": "hi"})
    out = db.list_all_sessions.invoke({})
    assert "s2" in out

def test_save_and_retrieve_file(db):
    db.save_file_to_database.invoke({"filename": "a.txt", "content": "data"})
    out = db.retrieve_file_from_database.invoke({"filename": "a.txt"})
    assert "data" in out

def test_list_files(db):
    db.save_file_to_database.invoke({"filename": "b.txt", "content": "x"})
    out = db.list_all_files_in_database.invoke({})
    assert "b.txt" in out

def test_search_database(db):
    out = db.search_database.invoke({"query": "Alice"})
    assert "Alice" in out

def test_empty_input_is_handled(db):
    out = db.query_student_info.invoke({"search_term": ""})
    assert "empty" in out.lower()

def test_like_wildcards_are_literal(db):
    out = db.query_student_info.invoke({"search_term": "%"})
    assert "No students match" in out
    out = db.search_database.invoke({"query": "_"})
    assert "No results" in out

def test_conversation_order_is_insertion_order(db):
    for i in range(5):
        db.store_conversation.invoke({"session_id": "order", "role": "user", "content": f"msg{i}"})
    out = db.retrieve_conversation_history.invoke({"session_id": "order"})
    positions = [out.index(f"msg{i}") for i in range(5)]
    assert positions == sorted(positions)
