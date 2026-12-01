#!/usr/bin/env python3
"""Stage and upload the verified SMM-I dataset to an unpublished Zenodo draft.

Uses a deposit:write token, never publishes, never deletes or overwrites an
existing remote file, and refuses unrelated or ambiguous drafts.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote, urlparse
import requests

ROOT = Path(__file__).resolve().parents[1]
PIN = "83db1ffc44e5be98ebfa66ac4b9bc19efc382f6b"
TAG = "v2026.12.1-rc.1"
BASE = "https://zenodo.org"
DEPOSITS = BASE + "/api/deposit/depositions"
MARKER = "SMM-I deposit key: smm-i-83db1ffc-20261201"
META_PATH = ROOT / "publication/zenodo/metadata.json"
BULK_PATH = "smm-i/results/bulk_archive_manifest.json"
SOURCE_NAME = "SMM-I-reproducibility-83db1ffc.tar.gz"
README_NAME = "README_SMM_I.md"
MANIFEST_NAME = "ZENODO_MANIFEST.json"
SUMS_NAME = "SHA256SUMS_ZENODO"
SOURCE_PATHS = [
    "smm-i", "LICENSE", "CITATION.cff", "requirements.txt",
    "docs/DATA.md", "docs/PROVENANCE.md", "docs/REPRODUCE.md",
    "docs/THIRD_PARTY.md", "docs/versions.json",
    "scripts/verify_smm_i.py", "scripts/check_derived.py",
    "scripts/test_theory.py", "scripts/download_bulk_archive.py",
    "scripts/import_smm_i.py",
]
class DepositError(RuntimeError):
    pass

def require(condition, message):
    if not condition:
        raise DepositError(message)

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def metadata():
    m = read_json(META_PATH)
    require(m["upload_type"] == "dataset" and MARKER in m["notes"],
            "Unexpected deposit metadata")
    require(m["access_right"] == "restricted" and "license" not in m,
            "The draft must leave final open-access rights for author review")
    return m

def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            size += len(chunk)
            sha.update(chunk)
            md5.update(chunk)
    return dict(name=path.name, size=size, sha256=sha.hexdigest(),
                md5=md5.hexdigest())

def bulk_manifest():
    m = json.loads(git("show", f"{PIN}:{BULK_PATH}"))
    require(m["asset_count"] == len(m["assets"]) == 38, "Unexpected bulk inventory")
    require(m["total_bytes"] == sum(x["size"] for x in m["assets"]) == 1463801977,
            "Unexpected bulk byte count")
    return m

def validate_files(directory, expected):
    got = {p.name for p in directory.iterdir() if p.is_file()}
    require(got == {x["name"] for x in expected},
            "Unexpected or missing payload files")
    require(all(p.is_file() and not p.is_symlink() for p in directory.iterdir()),
            "Payload must consist only of regular files")
    for record in expected:
        p = directory / record["name"]
        require(p.name == record["name"] and "/" not in record["name"],
                "Unsafe filename")
        h = hashes(p)
        for key in ("size", "sha256", "md5"):
            if key in record:
                require(h[key] == record[key], f"{key} mismatch: {p.name}")

def prepare(directory):
    require(not directory.exists() or not any(directory.iterdir()),
            "Choose a fresh empty payload directory")
    directory.mkdir(parents=True, exist_ok=True)
    require(git("rev-parse", TAG + "^{commit}").decode().strip() == PIN,
            "Software release tag no longer identifies the frozen commit")
    m = bulk_manifest()
    require(read_json(ROOT / BULK_PATH) == m, "Working manifest differs from frozen source")
    subprocess.run([sys.executable, str(ROOT / "scripts/download_bulk_archive.py"),
                    str(directory)], check=True)
    validate_files(directory, m["assets"])
    # Stable selected export of the exact software commit. Fixed gzip
    # timestamp and filename keep the stream deterministic across retries.
    target = directory / SOURCE_NAME
    with target.open("wb") as raw, gzip.GzipFile(filename="", mode="wb",
                                                fileobj=raw, mtime=0) as out:
        proc = subprocess.Popen(
            ["git", "-C", str(ROOT), "archive", "--format=tar",
             "--prefix=SMM-I-83db1ffc/", PIN, "--", *SOURCE_PATHS],
            stdout=subprocess.PIPE)
        try:
            shutil.copyfileobj(proc.stdout, out)
        finally:
            proc.stdout.close()
            require(proc.wait() == 0, "Pinned source export failed")
    shutil.copyfile(ROOT / "publication/zenodo/README_FOR_DATASET.md",
                    directory / README_NAME)
    records = [hashes(p) for p in sorted(directory.iterdir())]
    require(len(records) == 40, "Unexpected number of payload files")
    payload = dict(dataset_key=MARKER, source_release=TAG, source_commit=PIN,
                   archive_release_id=m["release_id"], original_asset_count=38,
                   original_asset_bytes=m["total_bytes"], files=records)
    (directory / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (directory / SUMS_NAME).write_text(
        "".join(f"{r['sha256']}  {r['name']}\n"
                for r in records + [hashes(directory / MANIFEST_NAME)]),
        encoding="utf-8")
    expected = inventory(directory)
    print(f"Prepared and verified {len(expected)} files; "
          f"{sum(x['size'] for x in expected)} bytes.", flush=True)

def inventory(directory):
    m = read_json(directory / MANIFEST_NAME)
    require(m["dataset_key"] == MARKER and m["source_commit"] == PIN and
            m["source_release"] == TAG, "Wrong payload version")
    records = m["files"]
    require(len(records) == 40 and len({x["name"] for x in records}) == 40,
            "Wrong payload count")
    by_name = {r["name"]: r for r in records}
    bulk = bulk_manifest()["assets"]
    for x in bulk:
        y = by_name[x["name"]]
        require(y["size"] == x["size"] and y["sha256"] == x["sha256"],
                "Payload differs from verified original asset: " + x["name"])
    require(set(by_name) == {x["name"] for x in bulk} | {SOURCE_NAME, README_NAME},
            "Unexpected nonoriginal payload")
    expected_sums = "".join(f"{r['sha256']}  {r['name']}\n"
                            for r in records + [hashes(directory / MANIFEST_NAME)])
    require((directory / SUMS_NAME).read_text() == expected_sums,
            "Payload checksum list differs from manifest")
    expected = records + [hashes(directory / MANIFEST_NAME), hashes(directory / SUMS_NAME)]
    validate_files(directory, expected)
    require(len(expected) == 42 and sum(x["size"] for x in expected) < 50_000_000_000,
            "Payload exceeds expected Zenodo quota")
    return expected

def trusted_url(url, host="zenodo.org"):
    p = urlparse(url)
    require(p.scheme == "https" and p.netloc == host and not p.fragment
            and not p.username and not p.password,
            "Refusing unexpected API destination")
    return url

class Client:
    def __init__(self, token=None):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "SMM-reproducibility-deposit/1.0 (+https://github.com/ipsissima/SMM)",
                                     "Accept": "application/json"})
        if token:
            self.session.headers["Authorization"] = "Bearer " + token
        self.token = token

    def request(self, method, url, *, expected=(200,), **kw):
        trusted_url(url)
        # Retry reads only. A lost create response must never produce a second
        # draft; a lost PUT response is reconciled via the file list.
        attempts = 4 if method == "GET" else 1
        for attempt in range(attempts):
            try:
                response = self.session.request(method, url, timeout=(30, 600),
                                                allow_redirects=False, **kw)
            except requests.RequestException as exc:
                if attempt + 1 == attempts:
                    raise DepositError(f"{method} transport error: {type(exc).__name__}") from None
                time.sleep(2**(attempt+1))
                continue
            if response.status_code in expected:
                return response
            if attempt + 1 < attempts and response.status_code in (429, 500, 502, 503, 504):
                response.close()
                time.sleep(2**(attempt+1))
                continue
            try:
                detail = str(response.json().get("message", ""))[:500]
            except (ValueError, AttributeError):
                detail = ""
            if self.token:
                detail = detail.replace(self.token, "[redacted]")
            raise DepositError(f"Zenodo {method} returned HTTP {response.status_code}. {detail}")
        raise DepositError("Unreachable HTTP retry state")

    def get(self, url, **kw):
        return self.request("GET", url, **kw).json()

    def find_or_create(self, requested_id=None):
        m = metadata()
        def matching(d):
            q = d.get("metadata") or {}
            return q.get("title") == m["title"] and MARKER in (q.get("notes") or "")
        if requested_id:
            require(str(requested_id).isdigit(), "Draft ID must be numeric")
            d = self.get(DEPOSITS + "/" + str(requested_id))
            require(matching(d), "Requested ID is not the expected SMM-I draft")
            require(not d.get("submitted"), "Requested record is already published")
            return d
        same_title, matches = [], []
        for page in range(1, 101):
            rows = self.get(DEPOSITS, params={"page":page,"size":100,"all_versions":1})
            require(isinstance(rows,list), "Unexpected deposition list")
            for d in rows:
                if (d.get("metadata") or {}).get("title") == m["title"]:
                    same_title.append(d)
                    if matching(d):
                        matches.append(d)
            if len(rows) < 100:
                break
        else:
            raise DepositError("Too many deposits for safe discovery; specify the existing draft ID")
        require(len(matches) <= 1, "Multiple matching drafts/records: inspect Zenodo and select a draft ID")
        if matches:
            d = matches[0]
            require(not d.get("submitted"), "Matching record is already published; verify it instead")
            return self.get(DEPOSITS + "/" + str(d["id"]))
        require(not same_title, "Existing record with this title requires manual review; no duplicate created")
        d = self.request("POST", DEPOSITS, expected=(201,), json={"metadata":m}).json()
        require(matching(d) and not d.get("submitted"), "Unexpected created draft metadata")
        return d

    def files(self, deposit_id):
        rows = self.get(DEPOSITS + "/" + str(deposit_id) + "/files")
        require(isinstance(rows,list), "Unexpected remote file list")
        return index_remote(rows)

def index_remote(rows):
    by_name = {}
    for r in rows:
        name = r.get("filename") or r.get("name") or r.get("key")
        require(isinstance(name,str) and name not in by_name, "Unrecognized/duplicate remote filename")
        size = r.get("filesize",r.get("size"))
        checksum = (r.get("checksum") or "").removeprefix("md5:")
        require(size is not None, "Remote file missing byte count: "+name)
        by_name[name] = dict(size=int(size), md5=checksum.lower())
    return by_name

def verify_remote(remote, expected, *, complete):
    index = {x["name"]:x for x in expected}
    require(set(remote) <= set(index), "Unexpected remote files; refusing changes")
    if complete:
        require(set(remote) == set(index), "Remote inventory is incomplete")
    for name,r in remote.items():
        local = index[name]
        require(r["size"] == local["size"] and r["md5"] == local["md5"],
                f"Existing file differs: {name}. Inspect/remove it in Zenodo before retrying.")

def upload(directory, requested_id=None):
    token = os.environ.get("ZENODO_TOKEN")
    require(bool(token), "Set ZENODO_TOKEN securely in GitHub Actions secrets")
    expected = inventory(directory)
    c = Client(token)
    draft = c.find_or_create(requested_id)
    ident = int(draft["id"])
    url = trusted_url(draft["links"]["bucket"]).rstrip("/")
    require(url.startswith(BASE+"/api/files/"), "Unexpected Zenodo bucket URL")
    draft_url = BASE + "/uploads/" + str(ident)
    # Log the draft ID before upload so a failed run can be resumed safely.
    print(f"Zenodo unpublished draft ID: {ident}", flush=True)
    print("Draft: "+draft_url, flush=True)
    doi = (draft.get("metadata",{}).get("prereserve_doi") or {}).get("doi")
    if doi:
        print("Reserved DOI (not registered): "+doi, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary,"a",encoding="utf-8") as f:
            f.write(f"## SMM-I Zenodo draft\n\nDraft ID: {ident}\n\n")
            f.write(f"[Open the unpublished draft]({draft_url})\n\n")
            if doi:
                f.write(f"Reserved DOI: {doi} (not registered until publication).\n\n")
    remote = c.files(ident)
    verify_remote(remote,expected,complete=False)
    for r in expected:
        name = r["name"]
        if name in remote:
            print("Already verified:",name,flush=True)
            continue
        endpoint = url + "/" + quote(name,safe="")
        try:
            with (directory/name).open("rb") as stream:
                c.request("PUT",endpoint,expected=(200,201),
                          headers={"Content-Type":"application/octet-stream"},data=stream)
        except DepositError as exc:
            # Reconcile a lost server response without replacing any file.
            remote = c.files(ident)
            verify_remote(remote,expected,complete=False)
            if name not in remote:
                raise DepositError(f"Upload interrupted at {name}; rerun to resume draft {ident}. {exc}") from None
        remote = c.files(ident)
        verify_remote(remote,expected,complete=False)
        require(name in remote,"Uploaded file not found in draft: "+name)
        print(f"Verified {name} ({r['size']} bytes, matching MD5)",flush=True)
    verify_remote(c.files(ident),expected,complete=True)
    d = c.get(DEPOSITS+"/"+str(ident))
    require(not d.get("submitted"),"Expected unpublished draft")
    result = dict(state="verified_unpublished_draft",draft_id=ident,
                  draft_url=draft_url,reserved_doi=doi,
                  verified_files=len(expected),verified_bytes=sum(x["size"] for x in expected),
                  source_commit=PIN,publication="not performed",
                  license="author review required")
    print("ZENODO_DRAFT_RESULT "+json.dumps(result,ensure_ascii=False),flush=True)
    if summary:
        with open(summary,"a",encoding="utf-8") as f:
            f.write(f"**Verified {len(expected)} files and {result['verified_bytes']:,} bytes.**\n\n")
            f.write("Every remote file matched its locally verified byte count and MD5. "
                    "No file was published. Review rights, switch to public visibility, "
                    "and publish in Zenodo only after author approval.\n")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    for name in ("prepare","upload"):
        s = sub.add_parser(name)
        s.add_argument("directory",type=Path)
        if name == "upload":
            s.add_argument("--draft-id",default=None)
    a = p.parse_args()
    try:
        if a.command == "prepare":
            prepare(a.directory.resolve())
        else:
            upload(a.directory.resolve(),a.draft_id)
    except DepositError as exc:
        sys.exit(str(exc))
if __name__ == "__main__":
    main()
