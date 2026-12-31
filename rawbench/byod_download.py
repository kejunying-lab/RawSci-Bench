"""Download user-selected BYOD sources without cookies or login credentials."""

import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler

HOSTS = set(("raw.githubusercontent.com bnci-horizon-2020.eu lampx.tugraz.at www.bbci.de drive.usercontent.google.com "
             "s3.amazonaws.com isic-archive.s3.amazonaws.com huggingface.co gnps.ucsd.edu massive.ucsd.edu "
             "casmi-contest.org").split())
HTTP = {"http://casmi-contest.org/2016/" + name for name in
        ("solutions_casmi2016_cat1.csv", "results-cat1.shtml", "category1.csv")}


def _url(url, redirect=False):
    u = urlsplit(url)
    cdn = redirect and u.netloc.endswith((".hf.co", ".huggingface.co", ".googleusercontent.com"))
    if url in HTTP or (u.scheme == "https" and u.netloc == u.hostname and (u.netloc in HOSTS or cdn)):
        return url
    raise ValueError("unexpected download host, scheme or credentials")


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, _url(newurl, True))


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source(path: Path, item: dict):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular source file: {path}")
    if item["check"] == "massive-index":
        match = re.search(r'var dataset_files = (\{[^\n]*\});', path.read_text(encoding="utf-8"))
        try:
            rows = json.loads(match[1])["row_data"] if match else []
            peaks = [(r["name"], int(str(r["size"]))) for r in rows
                     if r["collection"] == "peak" and r["name"].endswith(".mgf")]
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid MassIVE index: {path}") from exc
        if len(peaks) != 19 or len(dict(peaks)) != 19:
            raise ValueError(f"Expected 19 distinct MassIVE peak files: {path}")
        canonical = json.dumps(dict(peaks), sort_keys=True, separators=(",", ":"))
        actual = hashlib.sha256(canonical.encode()).hexdigest()
    elif item["check"] == "sha256":
        if path.stat().st_size != int(item["bytes"]):
            raise ValueError(f"Size mismatch: {path} (expected {item['bytes']} bytes)")
        actual = _digest(path)
    else:
        raise ValueError(f"Unknown source check: {item['check']}")
    if actual != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def download(sources: Path, task: str, items: list[dict]):
    opener = build_opener(ProxyHandler({}), _Redirect())
    if not re.fullmatch(r"[a-z0-9-]+", task):
        raise ValueError("Invalid task ID")
    root = sources.resolve() / task
    if root.is_symlink():
        raise ValueError(f"Refusing to download into a symlink: {root}")
    for item in items:
        relative = Path(item["path"])
        dest = root / relative
        if (item["benchmark"] != task or relative.is_absolute() or ".." in relative.parts
                or not dest.resolve().is_relative_to(root)):
            raise ValueError(f"Invalid source path for {task}: {relative}")
        if dest.exists() or dest.is_symlink():
            verify_source(dest, item)
            continue
        url = _url(item["url"])
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                staged = Path(tmp) / dest.name
                if sys.platform == "darwin" and urlsplit(url).hostname in {"gnps.ucsd.edu", "massive.ucsd.edu"}:
                    # Apple's curl uses the system trust store for the UCSD certificate chain.
                    # Disable user config and redirects. The same content checks apply.
                    subprocess.run(["/usr/bin/curl", "--disable", "--proto", "=https", "-fsS",
                                    "--max-time", "90", "--retry", "2", "--max-filesize", "4194304",
                                    "--output", staged, url], check=True)
                else:
                    limit = int(item["bytes"] or 4194304)
                    with opener.open(url, timeout=90) as response, staged.open("xb") as output:
                        for chunk in iter(lambda: response.read(1024 * 1024), b""):
                            if output.tell() + len(chunk) > limit:
                                raise ValueError(f"Response exceeds {limit} bytes")
                            output.write(chunk)
                verify_source(staged, item)
                staged.chmod(0o600)
                os.link(staged, dest)  # Publish atomically without replacing a concurrent download.
        except (OSError, ValueError, HTTPException, subprocess.CalledProcessError) as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            raise ValueError(f"{task}/{relative}: {detail}. Download manually from {url} "
                             f"to {dest}, then rerun the checks.") from exc
