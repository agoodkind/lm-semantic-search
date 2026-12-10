#!/usr/bin/env python3
"""Refresh pinned Hugging Face ONNX models, NuGet ONNX Runtime, and daulet/tokenizers."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import urllib.request

REGISTRY_PATH = pathlib.Path("internal/offlinemodel/registry.go")
ONNX_DIST_PATH = pathlib.Path("internal/onnxruntimedist/dist.go")
TOKENIZERS_PATH = pathlib.Path("internal/tokenizersdist/stage.go")
MAKEFILE_PATH = pathlib.Path("Makefile")
INSTALL_LIVE_TEST_PATH = pathlib.Path("test/installlive/install_live_test.go")

HF_API_BASE = "https://huggingface.co/api/models"
HF_RESOLVE_BASE = "https://huggingface.co"
NUGET_INDEX_URL = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/index.json"
NUGET_PKG_BASE = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime"
TOKENIZERS_RELEASE_URL = "https://api.github.com/repos/daulet/tokenizers/releases/latest"
HTTP_TIMEOUT_SECONDS = 300


def fetch_json(url: str, github_auth: bool = False) -> object:
    headers = {"User-Agent": "lms-onnx-updater/1.0"}
    if github_auth:
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
        if token:
            headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def download_sha256(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "lms-onnx-updater/1.0"})
    hasher = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def format_artifact_digest(sha256_hex: str, indent: str) -> str:
    chunks = [sha256_hex[i : i + 8] for i in range(0, 64, 8)]
    lines = ["artifactDigest("]
    for chunk in chunks:
        lines.append(f'{indent}\t"{chunk}",')
    lines.append(f"{indent})")
    return "\n".join(lines)


def resolve_hf_sha256(repository: str, revision: str, file_path: str) -> str:
    parent = str(pathlib.PurePosixPath(file_path).parent)
    tree_url = f"{HF_API_BASE}/{repository}/tree/{revision}"
    if parent != ".":
        tree_url = f"{tree_url}/{parent}"
    items = fetch_json(tree_url)
    if not isinstance(items, list):
        raise RuntimeError(f"unexpected tree response for {repository}@{revision}")
    for entry in items:
        if not isinstance(entry, dict) or entry.get("path") != file_path:
            continue
        lfs = entry.get("lfs")
        if isinstance(lfs, dict) and isinstance(lfs.get("oid"), str):
            return lfs["oid"]
        return download_sha256(f"{HF_RESOLVE_BASE}/{repository}/resolve/{revision}/{file_path}")
    raise RuntimeError(f"file {file_path} missing from {repository}@{revision}")


def replace_preset_digest(text: str, preset_key: str, field_name: str, sha256_hex: str) -> str:
    pattern = re.compile(
        rf"({preset_key}:\s*\{{.*?{field_name}:\s*)artifactDigest\(\n(?:\s*\"[0-9a-f]{{8}}\",\n){{8}}(\s*)\)",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        raise RuntimeError(f"could not locate {preset_key}.{field_name} in {REGISTRY_PATH}")
    replacement = match.group(1) + format_artifact_digest(sha256_hex, match.group(2))
    return text[: match.start()] + replacement + text[match.end() :]


def refresh_hf_models() -> None:
    text = REGISTRY_PATH.read_text(encoding="utf-8")
    specs = [
        (
            "EmbeddingGemma",
            "embeddingGemmaRevision",
            "onnx-community/embeddinggemma-300m-ONNX",
            [
                ("ModelSHA256", "onnx/model_q4.onnx"),
                ("ModelDataSHA256", "onnx/model_q4.onnx_data"),
                ("TokenizerSHA256", "tokenizer.json"),
            ],
        ),
        (
            "BGESmall",
            "bgeSmallRevision",
            "BAAI/bge-small-en-v1.5",
            [
                ("ModelSHA256", "onnx/model.onnx"),
                ("TokenizerSHA256", "tokenizer.json"),
            ],
        ),
    ]
    changed = False
    for preset_key, const_name, repository, files in specs:
        rev_match = re.search(rf'{const_name}\s*=\s*"([0-9a-f]{{40}})"', text)
        if rev_match is None:
            raise RuntimeError(f"missing {const_name} in {REGISTRY_PATH}")
        current_rev = rev_match.group(1)
        info = fetch_json(f"{HF_API_BASE}/{repository}")
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
            raise RuntimeError(f"unexpected HF response for {repository}")
        latest_rev = info["sha"]
        if latest_rev == current_rev:
            print(f"HF {repository}: already at {current_rev}")
            continue
        text = text.replace(f'{const_name} = "{current_rev}"', f'{const_name} = "{latest_rev}"', 1)
        for field_name, file_path in files:
            digest = resolve_hf_sha256(repository, latest_rev, file_path)
            text = replace_preset_digest(text, preset_key, field_name, digest)
        print(f"HF {repository}: updated {current_rev} -> {latest_rev}")
        changed = True
    if changed:
        REGISTRY_PATH.write_text(text, encoding="utf-8")


def semver_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def refresh_onnxruntime() -> None:
    dist_text = ONNX_DIST_PATH.read_text(encoding="utf-8")
    ver_match = re.search(r'Version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', dist_text)
    sha_match = re.search(r'packageSHA256\s*=\s*"([0-9a-f]{64})"', dist_text)
    if ver_match is None or sha_match is None:
        raise RuntimeError(f"missing Version or packageSHA256 in {ONNX_DIST_PATH}")
    current_ver = ver_match.group(1)
    current_sha = sha_match.group(1)

    index = fetch_json(NUGET_INDEX_URL)
    if not isinstance(index, dict) or not isinstance(index.get("versions"), list):
        raise RuntimeError("unexpected NuGet index response for Microsoft.ML.OnnxRuntime")
    stable = [v for v in index["versions"] if isinstance(v, str) and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v)]
    latest_ver = max(stable, key=semver_key)
    if semver_key(latest_ver) <= semver_key(current_ver):
        print(f"ONNX Runtime: already at {current_ver}")
        return

    pkg_url = f"{NUGET_PKG_BASE}/{latest_ver}/microsoft.ml.onnxruntime.{latest_ver}.nupkg"
    new_sha = download_sha256(pkg_url)
    dist_text = dist_text.replace(f'Version = "{current_ver}"', f'Version = "{latest_ver}"', 1)
    dist_text = dist_text.replace(f'packageSHA256 = "{current_sha}"', f'packageSHA256 = "{new_sha}"', 1)
    dist_text = dist_text.replace(f"libonnxruntime.{current_ver}.dylib", f"libonnxruntime.{latest_ver}.dylib")
    dist_text = dist_text.replace(f"libonnxruntime.so.{current_ver}", f"libonnxruntime.so.{latest_ver}")
    ONNX_DIST_PATH.write_text(dist_text, encoding="utf-8")

    mk_text = MAKEFILE_PATH.read_text(encoding="utf-8")
    mk_text = mk_text.replace(f"onnxruntime={current_ver}", f"onnxruntime={latest_ver}")
    mk_text = mk_text.replace(f"libonnxruntime.{current_ver}.dylib", f"libonnxruntime.{latest_ver}.dylib")
    mk_text = mk_text.replace(f"libonnxruntime.so.{current_ver}", f"libonnxruntime.so.{latest_ver}")
    MAKEFILE_PATH.write_text(mk_text, encoding="utf-8")

    if INSTALL_LIVE_TEST_PATH.exists():
        test_text = INSTALL_LIVE_TEST_PATH.read_text(encoding="utf-8")
        test_text = test_text.replace(f"libonnxruntime.{current_ver}.dylib", f"libonnxruntime.{latest_ver}.dylib")
        test_text = test_text.replace(f"libonnxruntime.so.{current_ver}", f"libonnxruntime.so.{latest_ver}")
        INSTALL_LIVE_TEST_PATH.write_text(test_text, encoding="utf-8")

    print(f"ONNX Runtime: updated {current_ver} -> {latest_ver} ({new_sha})")


def refresh_tokenizers() -> None:
    stage_text = TOKENIZERS_PATH.read_text(encoding="utf-8")
    ver_match = re.search(r'tokenizersVersion\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', stage_text)
    if ver_match is None:
        raise RuntimeError(f"missing tokenizersVersion in {TOKENIZERS_PATH}")
    current_ver = ver_match.group(1)

    release = fetch_json(TOKENIZERS_RELEASE_URL, github_auth=True)
    if not isinstance(release, dict) or not isinstance(release.get("tag_name"), str):
        raise RuntimeError("unexpected GitHub release response for daulet/tokenizers")
    latest_ver = release["tag_name"].lstrip("v")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", latest_ver):
        print(f"daulet/tokenizers: skipping non-semver release {release['tag_name']}")
        return
    if semver_key(latest_ver) <= semver_key(current_ver):
        print(f"daulet/tokenizers: already at {current_ver}")
        return

    stage_text = stage_text.replace(f'tokenizersVersion       = "{current_ver}"', f'tokenizersVersion       = "{latest_ver}"', 1)
    for filename in ("darwin-x86_64.tar.gz", "darwin-arm64.tar.gz", "linux-amd64.tar.gz", "linux-arm64.tar.gz"):
        url = f"https://github.com/daulet/tokenizers/releases/download/v{latest_ver}/libtokenizers.{filename}"
        new_sha = download_sha256(url)
        stage_text = re.sub(
            rf'(filename:\s*"{re.escape(filename)}",\n\s*sha256:\s*")[0-9a-f]{{64}}(")',
            rf"\g<1>{new_sha}\g<2>",
            stage_text,
            count=1,
        )
    TOKENIZERS_PATH.write_text(stage_text, encoding="utf-8")

    mk_text = MAKEFILE_PATH.read_text(encoding="utf-8")
    mk_text = mk_text.replace(f"tokenizers={current_ver}-", f"tokenizers={latest_ver}-")
    MAKEFILE_PATH.write_text(mk_text, encoding="utf-8")
    print(f"daulet/tokenizers: updated {current_ver} -> {latest_ver}")


def main() -> None:
    refresh_hf_models()
    refresh_onnxruntime()
    refresh_tokenizers()


if __name__ == "__main__":
    main()
