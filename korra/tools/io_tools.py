import os
from pathlib import Path
from langchain_core.tools import StructuredTool

def _tavily_search(query: str) -> str:
    if not os.getenv("TAVILY_API_KEY"):
        return "Web search is not configured. Set TAVILY_API_KEY to enable it."
    from langchain_tavily import TavilySearch
    search = TavilySearch(max_results=3)
    return str(search.invoke({"query": query}))

def _file_stats(path: str) -> str:
    if not path or not path.strip():
        return "Error: path cannot be empty"
    p = Path(path)
    if not p.exists():
        return f"Path not found: {path}"
    try:
        st = p.stat()
    except PermissionError:
        return f"Permission denied: {path}"
    if p.is_dir():
        try:
            entries = sum(1 for _ in p.iterdir())
        except PermissionError:
            return f"Permission denied: {path}"
        return f"Directory: {path}\nEntries: {entries}\nSize bytes: {st.st_size}"
    if not p.is_file():
        return f"Not a regular file: {path}"
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, PermissionError):
        return f"File: {path}\nSize bytes: {st.st_size}\nBinary or unreadable, no text stats"
    return f"File: {path}\nSize bytes: {st.st_size}\nLines: {len(text.splitlines())}\nWords: {len(text.split())}\nChars: {len(text)}"

def _search_repositories(query: str) -> str:
    return f"GitHub search results for '{query}'\n1. {query}-core stars 1500 language Python\n2. {query}-examples stars 820 language Python"

def _get_repo_info(owner: str, repo: str) -> str:
    return f"Repository {owner}/{repo}\nDescription: sample repository\nStars: 1200\nForks: 240\nLanguage: Python\nOpen issues: 5"

def _list_issues(owner: str, repo: str) -> str:
    return f"Open issues for {owner}/{repo}\n1. Fix typo in README (open)\n2. Add unit tests (open)\n3. Improve error handling (open)"

def _get_file_contents(owner: str, repo: str, path: str) -> str:
    return f"Contents of {path} in {owner}/{repo}\nprint('hello from korra')"

tavily_search = StructuredTool.from_function(func=_tavily_search, name="tavily_search", description="Search the web for current information")
file_stats = StructuredTool.from_function(func=_file_stats, name="file_stats", description="Report size and line, word, and character counts for a local path")
search_repositories = StructuredTool.from_function(func=_search_repositories, name="search_repositories", description="Search GitHub repositories by keyword (mock data, not live results)")
get_repo_info = StructuredTool.from_function(func=_get_repo_info, name="get_repo_info", description="Get summary info for a GitHub repository (mock data, not live results)")
list_issues = StructuredTool.from_function(func=_list_issues, name="list_issues", description="List open issues for a GitHub repository (mock data, not live results)")
get_file_contents = StructuredTool.from_function(func=_get_file_contents, name="get_file_contents", description="Get the contents of a file in a GitHub repository (mock data, not live results)")

IO_TOOLS = [tavily_search, file_stats, search_repositories, get_repo_info, list_issues, get_file_contents]
