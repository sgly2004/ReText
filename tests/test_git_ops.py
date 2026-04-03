import subprocess

import pytest

from tools.git_ops import TOOLS, make_handlers


@pytest.fixture
def git_repo(tmp_path):
    """Create a real temp git repo."""
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    # Initial commit so HEAD exists
    (tmp_path / "article.txt").write_text("Initial text.\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def test_tools_schema_names():
    names = {t["name"] for t in TOOLS}
    assert names == {"git_commit", "git_revert", "git_log"}


def test_git_commit_creates_commit(git_repo):
    from core.session import Session

    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)

    (git_repo / "article.txt").write_text("Modified text.\n")
    result = handlers["git_commit"](task_id="t_abc123", description="shorten intro")

    assert "commit_hash" in result
    assert len(result["commit_hash"]) == 40  # full SHA

    # Verify commit message contains task_id
    log = subprocess.run(
        ["git", "log", "--oneline", "-1"],
        cwd=git_repo,
        capture_output=True,
        text=True,
    ).stdout
    assert "[t_abc123]" in log


def test_git_commit_no_changes_returns_error(git_repo):
    from core.session import Session

    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_commit"](task_id="t_001", description="nothing changed")
    assert "error" in result or "nothing" in result.get("message", "").lower()


def test_git_log_returns_string(git_repo):
    from core.session import Session

    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_log"]()
    assert isinstance(result, str)
    assert "init" in result


def test_git_revert_finds_and_reverts(git_repo):
    from core.session import Session

    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)

    # Make a commit for t_xyz
    (git_repo / "article.txt").write_text("Changed by t_xyz.\n")
    handlers["git_commit"](task_id="t_xyz", description="some change")

    # Make another commit so we have something to revert to
    (git_repo / "article.txt").write_text("Changed again.\n")
    handlers["git_commit"](task_id="t_zzz", description="another change")

    result = handlers["git_revert"](task_id="t_xyz")
    assert "error" not in result
    assert "reverted" in result


def test_git_revert_not_found(git_repo):
    from core.session import Session

    session = Session(article_text="", workdir=git_repo)
    handlers = make_handlers(session)
    result = handlers["git_revert"](task_id="t_missing")
    assert "error" in result
