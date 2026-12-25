"""Unit and mocked-HTTP tests for GitHubService (github_service.py)."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.schemas.github import GitHubAnalyzeRequest
from app.services.github_service import (
    MAX_CONTENT_FETCHES,
    MAX_PATHS,
    GitHubService,
    _collect_paths,
    _github_error_hint,
    _raise_github,
)


def _response(
    status_code: int,
    url: str = "https://api.github.com/repos/owner/repo",
    json_body=None,
    text: str = "",
) -> httpx.Response:
    req = httpx.Request("GET", url)
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, request=req)
    return httpx.Response(status_code, text=text, request=req)


class TestGitHubErrorHandling:
    def test_error_hint_rate_limit(self):
        resp = _response(403, json_body={"message": "API rate limit exceeded for 1.2.3.4"})
        hint = _github_error_hint(resp)
        assert "rate limit" in hint.lower()
        assert "GITHUB_TOKEN" in hint

    def test_error_hint_generic_json_message(self):
        resp = _response(403, json_body={"message": "Forbidden resource"})
        assert _github_error_hint(resp) == "Forbidden resource"

    def test_error_hint_non_json_and_empty_body(self):
        long_text = "x" * 300
        resp_text = _response(502, text=long_text)
        assert len(_github_error_hint(resp_text)) == 240
        resp_empty = _response(503, text="")
        assert _github_error_hint(resp_empty) == "HTTP 503"

    def test_raise_github_status_codes(self):
        with pytest.raises(ValueError, match="not found or is private"):
            _raise_github(_response(404), "repo")
        with pytest.raises(ValueError, match="rate limit"):
            _raise_github(
                _response(403, json_body={"message": "API rate limit exceeded"}),
                "repo",
            )
        with pytest.raises(ValueError, match="rejected credentials"):
            _raise_github(_response(401, json_body={"message": "Bad credentials"}), "repo")
        with pytest.raises(ValueError, match="GitHub request failed \\(meta\\): Server boom"):
            _raise_github(_response(500, json_body={"message": "Server boom"}), "meta")

    def test_raise_github_200_is_noop(self):
        _raise_github(_response(200, json_body={"ok": True}), "repo")


class TestCollectPaths:
    @pytest.mark.asyncio
    async def test_collects_root_and_expands_priority_dirs_first(self):
        calls: list[str] = []

        async def fake_get(url: str, headers: dict[str, str]):
            calls.append(url)
            if url.endswith("/contents"):
                return _response(
                    200,
                    url=url,
                    json_body=[
                        {"path": "README.md", "type": "file"},
                        {"path": "zzz_misc", "type": "dir"},
                        {"path": "src", "type": "dir"},
                        {"path": "backend", "type": "dir"},
                    ],
                )
            if url.endswith("/contents/backend"):
                return _response(
                    200,
                    url=url,
                    json_body=[{"path": "backend/main.py", "type": "file"}],
                )
            if url.endswith("/contents/src"):
                return _response(
                    200,
                    url=url,
                    json_body=[{"path": "src/index.ts", "type": "file"}],
                )
            if url.endswith("/contents/zzz_misc"):
                return _response(
                    200,
                    url=url,
                    json_body=[{"path": "zzz_misc/note.txt", "type": "file"}],
                )
            return _response(404, url=url)

        client = MagicMock()
        client.get = AsyncMock(side_effect=fake_get)
        paths = await _collect_paths(client, "owner/repo", {})
        assert "README.md" in paths
        assert "backend/main.py" in paths
        assert "src/index.ts" in paths
        assert "zzz_misc/note.txt" in paths
        # Priority dirs (backend, src) are expanded before non-priority zzz_misc.
        assert calls.index("https://api.github.com/repos/owner/repo/contents/backend") < calls.index(
            "https://api.github.com/repos/owner/repo/contents/zzz_misc"
        )

    @pytest.mark.asyncio
    async def test_handles_single_file_dict_404_and_non_list(self):
        client = MagicMock()
        client.get = AsyncMock(
            return_value=_response(200, json_body={"type": "file", "path": "only.py"})
        )
        assert await _collect_paths(client, "o/r", {}) == ["only.py"]

        client.get = AsyncMock(return_value=_response(404))
        assert await _collect_paths(client, "o/r", {}) == []

        client.get = AsyncMock(return_value=_response(200, json_body="unexpected"))
        assert await _collect_paths(client, "o/r", {}) == []

    @pytest.mark.asyncio
    async def test_respects_fetch_and_path_caps(self):
        async def fake_get(url: str, headers: dict[str, str]):
            if url.endswith("/contents"):
                return _response(
                    200,
                    url=url,
                    json_body=[{"path": f"dir_{i}", "type": "dir"} for i in range(25)]
                    + [{"path": f"file_{i}.py", "type": "file"} for i in range(200)],
                )
            return _response(200, url=url, json_body=[])

        client = MagicMock()
        client.get = AsyncMock(side_effect=fake_get)
        paths = await _collect_paths(client, "o/r", {})
        assert len(paths) == MAX_PATHS
        assert client.get.call_count <= MAX_CONTENT_FETCHES

    @pytest.mark.asyncio
    async def test_rate_limit_in_contents_raises_value_error(self):
        client = MagicMock()
        client.get = AsyncMock(
            return_value=_response(403, json_body={"message": "API rate limit exceeded"})
        )
        with pytest.raises(ValueError, match="rate limit"):
            await _collect_paths(client, "o/r", {})


class TestGitHubServiceAnalyze:
    def _build_service(self, token: str = "") -> tuple[GitHubService, MagicMock]:
        llm = MagicMock()
        llm.analyze_github_repo.return_value = "OVERVIEW:\nGreat repo."
        settings = MagicMock(github_token=token)
        with (
            patch("app.services.github_service.LLMClient", return_value=llm),
            patch("app.services.github_service.get_settings", return_value=settings),
        ):
            svc = GitHubService()
        return svc, llm

    def _mock_async_client(self, get_impl):
        fake_client = MagicMock()
        fake_client.get = AsyncMock(side_effect=get_impl)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=fake_client)
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm, fake_client

    def test_headers_include_bearer_only_when_token_set(self):
        svc_anon, _ = self._build_service(token="")
        assert "Authorization" not in svc_anon._headers()
        svc_auth, _ = self._build_service(token="gh-test-token")
        assert svc_auth._headers()["Authorization"] == "Bearer gh-test-token"

    @pytest.mark.asyncio
    async def test_analyze_happy_path_decodes_readme_and_caps_tree(self):
        svc, llm = self._build_service(token="tok")
        raw_readme = b"# Title\nHello {braces} \xff\n"
        encoded_readme = base64.b64encode(raw_readme).decode("ascii")
        many_files = [{"path": f"f{i:03d}.py", "type": "file"} for i in range(95)]

        async def fake_get(url: str, headers: dict[str, str]):
            assert headers["Authorization"] == "Bearer tok"
            if url.endswith("/repos/acme/demo"):
                return _response(
                    200,
                    url=url,
                    json_body={
                        "description": "Demo repo",
                        "language": "Python",
                        "stargazers_count": 42,
                        "forks_count": 7,
                        "topics": ["ai", "rag"],
                        "default_branch": "develop",
                    },
                )
            if url.endswith("/languages"):
                return _response(200, url=url, json_body={"Python": 9000, "Shell": 100})
            if url.endswith("/readme"):
                return _response(200, url=url, json_body={"content": encoded_readme})
            if url.endswith("/contents"):
                return _response(200, url=url, json_body=many_files)
            return _response(404, url=url)

        cm, _ = self._mock_async_client(fake_get)
        with patch("app.services.github_service.httpx.AsyncClient", return_value=cm):
            result = await svc.analyze(GitHubAnalyzeRequest(repo_url="https://github.com/acme/demo.git"))

        assert result.meta.full_name == "acme/demo"
        assert result.meta.stars == 42
        assert result.meta.forks == 7
        assert result.meta.default_branch == "develop"
        assert result.meta.languages == {"Python": 9000, "Shell": 100}
        assert len(result.file_tree) == 80
        assert result.ai_analysis == "OVERVIEW:\nGreat repo."

        call_kwargs = llm.analyze_github_repo.call_args.kwargs
        assert call_kwargs["repo_full_name"] == "acme/demo"
        assert "Hello {braces}" in call_kwargs["readme_excerpt"]
        assert "Python: 9000 bytes" in call_kwargs["languages_block"]

    @pytest.mark.asyncio
    async def test_analyze_missing_readme_languages_and_empty_tree_fallback(self):
        svc, llm = self._build_service()

        async def fake_get(url: str, headers: dict[str, str]):
            if url.endswith("/repos/acme/empty"):
                return _response(200, url=url, json_body={})
            if url.endswith("/languages"):
                return _response(500, url=url, text="boom")
            if url.endswith("/readme"):
                return _response(404, url=url)
            if url.endswith("/contents"):
                return _response(200, url=url, json_body=[])
            return _response(404, url=url)

        cm, _ = self._mock_async_client(fake_get)
        with patch("app.services.github_service.httpx.AsyncClient", return_value=cm):
            result = await svc.analyze(GitHubAnalyzeRequest(repo_url="https://github.com/acme/empty"))

        assert result.meta.languages == {}
        assert result.meta.default_branch == "main"
        assert len(result.file_tree) == 1
        assert "Could not list repository contents" in result.file_tree[0]
        assert llm.analyze_github_repo.call_args.kwargs["readme_excerpt"] == ""

    @pytest.mark.asyncio
    async def test_analyze_unexpected_tree_error_falls_back_gracefully(self):
        svc, _ = self._build_service()

        async def fake_get(url: str, headers: dict[str, str]):
            if url.endswith("/repos/acme/err"):
                return _response(200, url=url, json_body={"description": "x"})
            return _response(404, url=url)

        cm, _ = self._mock_async_client(fake_get)
        with (
            patch("app.services.github_service.httpx.AsyncClient", return_value=cm),
            patch("app.services.github_service._collect_paths", side_effect=RuntimeError("boom")),
        ):
            result = await svc.analyze(GitHubAnalyzeRequest(repo_url="https://github.com/acme/err"))
        assert "Could not list repository contents" in result.file_tree[0]

    @pytest.mark.asyncio
    async def test_analyze_propagates_repo_404_403_401_and_invalid_url(self):
        svc, llm = self._build_service()
        with pytest.raises(ValueError, match="github.com"):
            await svc.analyze(GitHubAnalyzeRequest(repo_url="https://gitlab.com/a/b"))

        for status, body, pattern in [
            (404, {"message": "Not Found"}, "not found or is private"),
            (403, {"message": "API rate limit exceeded"}, "rate limit"),
            (401, {"message": "Bad credentials"}, "rejected credentials"),
        ]:
            async def fake_get(url: str, headers: dict[str, str], _s=status, _b=body):
                return _response(_s, url=url, json_body=_b)

            cm, _ = self._mock_async_client(fake_get)
            with patch("app.services.github_service.httpx.AsyncClient", return_value=cm):
                with pytest.raises(ValueError, match=pattern):
                    await svc.analyze(GitHubAnalyzeRequest(repo_url="https://github.com/acme/priv"))

        llm.analyze_github_repo.assert_not_called()
