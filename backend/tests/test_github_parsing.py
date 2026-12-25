"""Tests for GitHub URL parsing and language formatting (github_service.py)."""

from __future__ import annotations

import pytest

from app.services.github_service import (
    _format_languages,
    _normalize_github_url,
    _parse_repo_url,
)


class TestNormalizeGitHubUrl:
    def test_full_https_url(self):
        assert _normalize_github_url("https://github.com/owner/repo") == "https://github.com/owner/repo"

    def test_adds_https_prefix(self):
        assert _normalize_github_url("github.com/owner/repo") == "https://github.com/owner/repo"

    def test_strips_whitespace(self):
        assert _normalize_github_url("  https://github.com/owner/repo  ") == "https://github.com/owner/repo"

    def test_empty_url_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _normalize_github_url("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _normalize_github_url("   ")


class TestParseRepoUrl:
    def test_standard_url(self):
        assert _parse_repo_url("https://github.com/facebook/react") == ("facebook", "react")

    def test_url_with_git_suffix(self):
        assert _parse_repo_url("https://github.com/owner/repo.git") == ("owner", "repo")

    def test_url_with_trailing_slash(self):
        assert _parse_repo_url("https://github.com/owner/repo/") == ("owner", "repo")

    def test_url_with_extra_path(self):
        assert _parse_repo_url("https://github.com/owner/repo/tree/main") == ("owner", "repo")

    def test_www_prefix_accepted(self):
        assert _parse_repo_url("https://www.github.com/owner/repo") == ("owner", "repo")

    def test_non_github_host_rejected(self):
        with pytest.raises(ValueError, match="github.com"):
            _parse_repo_url("https://gitlab.com/owner/repo")

    def test_missing_repo_name_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            _parse_repo_url("https://github.com/owner")

    def test_bare_domain_rejected(self):
        with pytest.raises(ValueError, match="Invalid GitHub URL"):
            _parse_repo_url("https://github.com/")

    def test_http_protocol_accepted(self):
        assert _parse_repo_url("http://github.com/owner/repo") == ("owner", "repo")

    def test_owner_with_hyphens_and_dots(self):
        assert _parse_repo_url("https://github.com/my-org.io/my-repo.py") == ("my-org.io", "my-repo.py")

    def test_invalid_owner_characters_rejected(self):
        with pytest.raises(ValueError, match="Invalid owner or repository"):
            _parse_repo_url("https://github.com/owner$bad/repo")


class TestFormatLanguages:
    def test_formats_languages_sorted_descending(self):
        langs = {"CSS": 100, "Python": 50000, "JS": 30000}
        lines = _format_languages(langs).strip().split("\n")
        assert "Python: 50000 bytes" in lines[0]
        assert "JS: 30000 bytes" in lines[1]

    def test_empty_languages(self):
        assert "None" in _format_languages({})
