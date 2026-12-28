"""Check the dependency-pin updater without network or package installation."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse

import pytest


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / ".github/scripts/update_core_pin.py"
WORKFLOW = REPO / ".github/workflows/dtcc-core-contract.yml"
CORE = "dtcc-core @ git+https://github.com/dtcc-platform/dtcc-core.git@"
SHA = "a" * 40
TAG = "v0.9.8"

_SPEC = importlib.util.spec_from_file_location("update_core_pin", SCRIPT)
update_core_pin = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(update_core_pin)


class FakeHttpResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.mark.parametrize("previous", ["develop", "b" * 40, "v0.9.7"])
@pytest.mark.parametrize(
    ("flag", "target"),
    [("--sha", SHA), ("--ref", SHA), ("--ref", TAG)],
)
def test_base_and_volume_extra_pin_together(tmp_path, previous, flag, target):
    project = tmp_path / "pyproject.toml"
    volume = CORE.replace("dtcc-core @", "dtcc-core[volume] @")
    project.write_text(f'"{CORE}{previous}",\n"{volume}{previous}",\nother-package\n')
    subprocess.run(
        [sys.executable, str(SCRIPT), "--project", str(project), flag, target],
        check=True,
        capture_output=True,
    )
    assert project.read_text() == f'"{CORE}{target}",\n"{volume}{target}",\nother-package\n'


@pytest.mark.parametrize(("flag", "target"), [("--sha", SHA), ("--ref", TAG)])
def test_single_and_mixed_toml_quotes_update_both_pins(tmp_path, flag, target):
    project = tmp_path / "pyproject.toml"
    volume = CORE.replace("dtcc-core @", "dtcc-core[volume] @")
    previous = "b" * 40
    project.write_text(
        f'dependencies = [\n  "{CORE}{previous}",\n]\n'
        f"helmholtz-mesh = ['{volume}{previous}']\n",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(SCRIPT), "--project", str(project), flag, target],
        check=True,
        capture_output=True,
    )
    assert project.read_text(encoding="utf-8") == (
        f'dependencies = [\n  "{CORE}{target}",\n]\n'
        f"helmholtz-mesh = ['{volume}{target}']\n"
    )


@pytest.mark.parametrize(
    ("flag", "value", "contents"),
    [
        ("--sha", "invalid", CORE + "develop"),
        ("--sha", TAG, CORE + "develop"),
        ("--ref", "invalid", CORE + "develop"),
        ("--ref", "0.9.8", CORE + "develop"),
        ("--ref", "v0.9", CORE + "develop"),
        ("--ref", "v01.0.0", CORE + "develop"),
        ("--ref", "v0.9.8-rc.1", CORE + "develop"),
        ("--ref", "v0.9.8+meta", CORE + "develop"),
        ("--ref", SHA, "other-package"),
        ("--ref", TAG, CORE + "v0.9.8-rc.1"),
    ],
)
def test_invalid_update_does_not_modify_project(tmp_path, flag, value, contents):
    project = tmp_path / "pyproject.toml"
    project.write_text(contents)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--project", str(project), flag, value],
        capture_output=True,
    )
    assert result.returncode != 0
    assert project.read_text() == contents


def test_resolve_core_ref_passes_sha_without_network(monkeypatch):
    def fail_urlopen(*args, **kwargs):
        raise AssertionError("SHA ref should not call GitHub API")

    monkeypatch.setattr(update_core_pin.urllib.request, "urlopen", fail_urlopen)
    assert update_core_pin.resolve_core_ref(SHA) == SHA


@pytest.mark.parametrize("depth", [0, 1, 5])
def test_resolve_core_ref_peels_lightweight_and_annotated_immutable_tags(monkeypatch, depth):
    shas = [f"{i:040x}" for i in range(1, depth + 1)]
    tag_objects = {}
    if depth == 0:
        tag_ref = {"object": {"sha": SHA, "type": "commit"}}
    else:
        tag_ref = {"object": {"sha": shas[0], "type": "tag"}}
        for idx, sha in enumerate(shas):
            if idx + 1 < depth:
                tag_objects[sha] = {"object": {"sha": shas[idx + 1], "type": "tag"}}
            else:
                tag_objects[sha] = {"object": {"sha": SHA, "type": "commit"}}

    hits = []

    def fake_urlopen(req, timeout=20):
        path = urllib.parse.urlsplit(req.full_url).path
        hits.append((path, req.get_header("Authorization")))
        if path == f"/repos/dtcc-platform/dtcc-core/releases/tags/{TAG}":
            return FakeHttpResponse(
                {
                    "tag_name": TAG,
                    "draft": False,
                    "prerelease": False,
                    "immutable": True,
                }
            )
        if path == f"/repos/dtcc-platform/dtcc-core/git/ref/tags/{TAG}":
            return FakeHttpResponse(tag_ref)
        prefix = "/repos/dtcc-platform/dtcc-core/git/tags/"
        if path.startswith(prefix) and path[len(prefix) :] in tag_objects:
            return FakeHttpResponse(tag_objects[path[len(prefix) :]])
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(update_core_pin.urllib.request, "urlopen", fake_urlopen)
    resolved = update_core_pin.resolve_core_ref(TAG, github_token="tok")
    assert resolved == SHA
    expected_paths = [
        f"/repos/dtcc-platform/dtcc-core/releases/tags/{TAG}",
        f"/repos/dtcc-platform/dtcc-core/git/ref/tags/{TAG}",
        *[f"/repos/dtcc-platform/dtcc-core/git/tags/{sha}" for sha in shas],
    ]
    assert [path for path, _ in hits] == expected_paths
    assert all(auth == "Bearer tok" for _, auth in hits)


def test_resolve_core_ref_rejects_sixth_nested_tag_without_sixth_fetch(monkeypatch):
    shas = [f"{i:040x}" for i in range(1, 7)]
    tag_objects = {
        shas[idx]: {
            "object": {
                "sha": shas[idx + 1] if idx + 1 < 6 else SHA,
                "type": "tag" if idx + 1 < 6 else "commit",
            }
        }
        for idx in range(6)
    }
    hits = []

    def fake_urlopen(req, timeout=20):
        path = urllib.parse.urlsplit(req.full_url).path
        hits.append(path)
        if path == f"/repos/dtcc-platform/dtcc-core/releases/tags/{TAG}":
            return FakeHttpResponse(
                {"tag_name": TAG, "draft": False, "prerelease": False, "immutable": True}
            )
        if path == f"/repos/dtcc-platform/dtcc-core/git/ref/tags/{TAG}":
            return FakeHttpResponse({"object": {"sha": shas[0], "type": "tag"}})
        prefix = "/repos/dtcc-platform/dtcc-core/git/tags/"
        if path.startswith(prefix) and path[len(prefix) :] in tag_objects:
            return FakeHttpResponse(tag_objects[path[len(prefix) :]])
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(update_core_pin.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="exceeded maximum peel depth \\(5\\)"):
        update_core_pin.resolve_core_ref(TAG)
    tag_fetches = [path for path in hits if "/git/tags/" in path]
    assert tag_fetches == [f"/repos/dtcc-platform/dtcc-core/git/tags/{sha}" for sha in shas[:5]]


@pytest.mark.parametrize(
    ("release", "tag_ref", "match"),
    [
        (None, {"object": {"sha": SHA, "type": "commit"}}, "HTTP 404"),
        (
            {"tag_name": TAG, "draft": True, "prerelease": False, "immutable": True},
            {"object": {"sha": SHA, "type": "commit"}},
            "draft release",
        ),
        (
            {"tag_name": TAG, "draft": False, "prerelease": True, "immutable": True},
            {"object": {"sha": SHA, "type": "commit"}},
            "prerelease",
        ),
        (
            {"tag_name": TAG, "draft": False, "prerelease": False, "immutable": False},
            {"object": {"sha": SHA, "type": "commit"}},
            "not an immutable",
        ),
        (
            {"tag_name": TAG, "draft": False, "prerelease": False},
            {"object": {"sha": SHA, "type": "commit"}},
            "not an immutable",
        ),
        (
            {"tag_name": "v0.9.9", "draft": False, "prerelease": False, "immutable": True},
            {"object": {"sha": SHA, "type": "commit"}},
            "does not match",
        ),
        (
            {"tag_name": TAG, "draft": False, "prerelease": False, "immutable": True},
            {"object": {"sha": SHA, "type": "tree"}},
            "unexpected tag target type",
        ),
    ],
)
def test_resolve_core_ref_rejects_invalid_releases(monkeypatch, release, tag_ref, match):
    def fake_urlopen(req, timeout=20):
        path = urllib.parse.urlsplit(req.full_url).path
        if path == f"/repos/dtcc-platform/dtcc-core/releases/tags/{TAG}":
            if release is None:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return FakeHttpResponse(release)
        if path == f"/repos/dtcc-platform/dtcc-core/git/ref/tags/{TAG}":
            return FakeHttpResponse(tag_ref)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(update_core_pin.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match=match):
        update_core_pin.resolve_core_ref(TAG)


@pytest.mark.parametrize(
    "git_source",
    [
        f"https://github.com/dtcc-platform/dtcc-core.git?tag={TAG}#{SHA}",
        f"https://github.com/dtcc-platform/dtcc-core.git?rev={SHA}#{SHA}",
    ],
)
def test_verify_lock_core_commit_accepts_matching_sha(tmp_path, git_source):
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f'[[package]]\nname = "dtcc-core"\nversion = "0.9.8"\nsource = {{ git = "{git_source}" }}\n',
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--verify-lock",
            str(lock),
            "--expected-sha",
            SHA,
        ],
        check=True,
        capture_output=True,
    )


def test_verify_lock_core_commit_rejects_mismatch_and_missing(tmp_path):
    lock = tmp_path / "uv.lock"
    other = "b" * 40
    lock.write_text(
        f'[[package]]\nname = "dtcc-core"\nversion = "0.9.8"\n'
        f'source = {{ git = "https://github.com/dtcc-platform/dtcc-core.git?tag={TAG}#{other}" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected"):
        update_core_pin.verify_lock_core_commit(lock, SHA)

    empty_lock = tmp_path / "empty.lock"
    empty_lock.write_text("version = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 1 dtcc-core"):
        update_core_pin.verify_lock_core_commit(empty_lock, SHA)


def test_contract_workflow_uses_release_aware_pin_helpers():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "core_ref:" in text
    assert "--resolve-only --ref" in text
    assert "--verify-lock uv.lock --expected-sha" in text
    assert "direct_url.json" in text
