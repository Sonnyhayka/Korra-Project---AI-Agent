from tools import io_tools as io

def test_tavily_fallback(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    out = io.tavily_search.invoke({"query": "anything"})
    assert "not configured" in out.lower()

def test_file_stats_text(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("alpha beta\ngamma\n", encoding="utf-8")
    out = io.file_stats.invoke({"path": str(f)})
    assert "Lines: 2" in out
    assert "Words: 3" in out

def test_file_stats_missing():
    out = io.file_stats.invoke({"path": "no_such_file_12345.txt"})
    assert "not found" in out.lower()

def test_file_stats_empty():
    out = io.file_stats.invoke({"path": ""})
    assert "empty" in out.lower()

def test_github_search_mock():
    out = io.search_repositories.invoke({"query": "langgraph"})
    assert "langgraph" in out

def test_github_repo_info_mock():
    out = io.get_repo_info.invoke({"owner": "octocat", "repo": "hello"})
    assert "octocat/hello" in out

def test_github_issues_mock():
    out = io.list_issues.invoke({"owner": "octocat", "repo": "hello"})
    assert "octocat/hello" in out

def test_github_file_contents_mock():
    out = io.get_file_contents.invoke({"owner": "octocat", "repo": "hello", "path": "README.md"})
    assert "README.md" in out

def test_file_stats_device_does_not_hang():
    out = io.file_stats.invoke({"path": "/dev/zero"})
    assert "not a regular file" in out.lower()

def test_github_tools_marked_as_mock():
    for tool in (io.search_repositories, io.get_repo_info, io.list_issues, io.get_file_contents):
        assert "mock" in tool.description.lower()
