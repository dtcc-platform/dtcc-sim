"""Pin every Core dependency, including extras, to one tested release or commit."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tomllib
import urllib.error
import urllib.request


DEFAULT_GITHUB_API_URL = "https://api.github.com"
DEFAULT_CORE_REPO = "dtcc-platform/dtcc-core"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
RELEASE_TAG_RE = re.compile(r"^v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)$")
MAX_TAG_PEEL_DEPTH = 5


def validate_core_ref(ref):
    if not (RELEASE_TAG_RE.fullmatch(ref) or SHA_RE.fullmatch(ref)):
        raise ValueError(
            "Core ref must be a release tag (vX.Y.Z) or a full lowercase 40-character SHA"
        )


def github_api_get(api_url, path, token="", timeout=20):
    url = api_url.rstrip("/") + path
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "dtcc-sim-core-pin",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"GitHub API request {path} failed: HTTP {exc.code} {exc.reason}"
        ) from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(f"GitHub API request {path} failed: {exc}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"GitHub API request {path} returned invalid JSON: {exc}") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"GitHub API request {path} returned unexpected JSON type")
    return data


def resolve_core_ref(
    ref,
    github_api_url=DEFAULT_GITHUB_API_URL,
    core_repo=DEFAULT_CORE_REPO,
    github_token="",
):
    """Resolve a Core release tag (vX.Y.Z) or full SHA to a verified 40-char commit SHA."""
    validate_core_ref(ref)
    if SHA_RE.fullmatch(ref):
        return ref

    release_data = github_api_get(
        github_api_url,
        f"/repos/{core_repo}/releases/tags/{ref}",
        github_token,
    )
    if release_data.get("tag_name") != ref:
        raise RuntimeError(
            f"GitHub API release tag_name {release_data.get('tag_name')!r} "
            f"does not match requested release {ref!r}"
        )
    if release_data.get("draft") is not False:
        raise RuntimeError(f"dtcc-core release {ref} is a draft release and cannot be pinned")
    if release_data.get("prerelease") is not False:
        raise RuntimeError(f"dtcc-core release {ref} is a prerelease and cannot be pinned")
    if release_data.get("immutable") is not True:
        raise RuntimeError(
            f"dtcc-core release {ref} is not an immutable GitHub release "
            f"(immutable={release_data.get('immutable')!r})"
        )

    ref_data = github_api_get(
        github_api_url,
        f"/repos/{core_repo}/git/ref/tags/{ref}",
        github_token,
    )
    obj = ref_data.get("object")
    for peel in range(MAX_TAG_PEEL_DEPTH + 1):
        if not isinstance(obj, dict):
            raise RuntimeError(f"GitHub API returned invalid tag ref object for {core_repo} {ref}")
        obj_type = obj.get("type")
        sha = obj.get("sha", "")
        if not SHA_RE.fullmatch(sha):
            raise RuntimeError(f"GitHub API returned invalid tag SHA for {core_repo} {ref}")
        if obj_type == "commit":
            return sha
        if obj_type != "tag":
            raise RuntimeError(
                f"GitHub API returned unexpected tag target type {obj_type!r} for {core_repo} {ref}"
            )
        if peel == MAX_TAG_PEEL_DEPTH:
            break
        tag_obj = github_api_get(
            github_api_url,
            f"/repos/{core_repo}/git/tags/{sha}",
            github_token,
        )
        obj = tag_obj.get("object")
    raise RuntimeError(
        f"GitHub API tag {ref} for {core_repo} exceeded maximum peel depth ({MAX_TAG_PEEL_DEPTH})"
    )


def update_pin(path, ref):
    validate_core_ref(ref)
    text = path.read_text(encoding="utf-8")
    pattern = (
        r"(dtcc-core(?:\[[^\]\n]+\])? @ git\+https://github\.com/"
        r"dtcc-platform/dtcc-core\.git@)"
        r"(?:develop|[0-9a-f]{40}|v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
        r"""(?=["'\s,;]|$)"""
    )
    updated, count = re.subn(pattern, lambda match: match[1] + ref, text)
    if count == 0:
        raise ValueError("No supported dtcc-core dependencies found")
    path.write_text(updated, encoding="utf-8")


def verify_lock_core_commit(lock_path, expected_sha):
    if not SHA_RE.fullmatch(expected_sha):
        raise ValueError("Expected Core commit must be a full lowercase 40-character SHA")
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = [
        pkg
        for pkg in data.get("package", [])
        if isinstance(pkg, dict) and pkg.get("name") == "dtcc-core"
    ]
    if len(packages) != 1:
        raise ValueError(f"Expected 1 dtcc-core package entry in {lock_path}, found {len(packages)}")
    source = packages[0].get("source")
    git_url = source.get("git", "") if isinstance(source, dict) else ""
    _, sep, locked_sha = git_url.partition("#")
    if not sep or not SHA_RE.fullmatch(locked_sha):
        raise ValueError(f"Invalid dtcc-core git source in {lock_path}: {git_url!r}")
    if locked_sha != expected_sha:
        raise ValueError(
            f"uv.lock pinned dtcc-core to {locked_sha}, expected {expected_sha}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ref_group = parser.add_mutually_exclusive_group()
    ref_group.add_argument("--ref", help="dtcc-core release tag (vX.Y.Z) or full 40-char SHA")
    ref_group.add_argument("--sha", help="Full lowercase 40-character dtcc-core commit SHA")
    parser.add_argument("--project", type=Path, default=Path("pyproject.toml"))
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Resolve --ref/--sha to a verified 40-char commit SHA and print it",
    )
    parser.add_argument("--verify-lock", type=Path, help="Verify uv.lock pins dtcc-core to --expected-sha")
    parser.add_argument("--expected-sha", help="Expected 40-char dtcc-core commit SHA for --verify-lock")
    args = parser.parse_args(argv)

    if args.verify_lock is not None:
        if not args.expected_sha:
            parser.error("--verify-lock requires --expected-sha")
        verify_lock_core_commit(args.verify_lock, args.expected_sha)
        return 0

    if args.sha is not None:
        if not SHA_RE.fullmatch(args.sha):
            raise ValueError("Core revision must be a full lowercase 40-character SHA")
        ref = args.sha
    elif args.ref is not None:
        ref = args.ref
    else:
        parser.error("one of --ref, --sha, or --verify-lock is required")

    if args.resolve_only:
        sha = resolve_core_ref(
            ref,
            github_api_url=os.environ.get("GITHUB_API_URL", DEFAULT_GITHUB_API_URL),
            core_repo=os.environ.get("DTCC_CORE_GITHUB_REPO", DEFAULT_CORE_REPO),
            github_token=os.environ.get("GITHUB_TOKEN", ""),
        )
        print(sha)
        return 0

    update_pin(args.project, ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
