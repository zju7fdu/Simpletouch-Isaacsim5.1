"""Private-only, write-once transfers. No torch import on the input publisher."""

from pathlib import Path
import hashlib
import re
import time

from huggingface_hub import CommitOperationAdd, HfApi, constants, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

# Digest of 184 sorted SHA256 lines. No private names or identities in Git.
INPUT_DIGEST = "14983370b4b9b0e509ce36dd06940f948e4a0fb5712963d02695123513078f6b"
INDEX = "INPUTS.sha256"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(src):
    if isinstance(src, bytes):
        return hashlib.sha256(src).hexdigest()
    require(src.is_file() and not src.is_symlink(), f"Missing or linked file: {src}")
    with src.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe_name(s):
    require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./-]*", s)
        and all(c not in ("", ".", "..") for c in s.split("/")),
        f"Unsafe file name {s!r}",
    )
    return s


def index_files(raw):
    require(sha(raw) == INPUT_DIGEST, "Wrong input inventory. Use the sealed F3 train/dev release.")
    data = {}
    for line in raw.decode().splitlines():
        digest, name = line.split("  ", 1)
        require(
            safe_name(name).startswith("inputs/") and re.fullmatch("[a-f0-9]{64}", digest),
            "Bad input entry",
        )
        data[name] = digest
    require(len(data) == 184, "Wrong number of input files")
    return data


def inspect_inputs(folder):
    root = folder.resolve(strict=True)
    files = {}
    for f in sorted(root.rglob("*")):
        require(not f.is_symlink(), "Linked files are excluded from input releases")
        if f.is_file():
            files[safe_name("inputs/" + f.relative_to(root).as_posix())] = f
    require(
        len(files) == 184, "Expected exactly 184 files. Select only the original inputs directory."
    )
    raw = "".join(f"{sha(files[k])}  {k}\n" for k in sorted(files)).encode()
    index_files(raw)
    print(
        f"Verified {len(files)} inputs, {sum(f.stat().st_size for f in files.values())} bytes, {INPUT_DIGEST}"
    )
    return files, raw


def same_file(f, src, expected):
    size = len(src) if isinstance(src, bytes) else src.stat().st_size
    if f.size != size:
        return False
    if f.lfs is not None:
        return f.lfs.sha256 == expected
    # Hub stores small text files as ordinary Git blobs.
    if size > 32 * 1024**2:
        return False
    b = src if isinstance(src, bytes) else src.read_bytes()
    return (
        hashlib.sha1(f"blob {size}\0".encode() + b, usedforsecurity=False).hexdigest() == f.blob_id
    )


class PrivateRepo:
    def __init__(self, repo, kind):
        require(kind in ("dataset", "model") and repo.count("/") == 1, "Specify owner/repository")
        require(
            constants.ENDPOINT == "https://huggingface.co",
            "Only the official Hub endpoint is enabled",
        )
        self.repo, self.kind = repo, kind
        self.api = HfApi(token=True)
        self.ids = dict(repo_id=repo, repo_type=kind, token=True)

    def revision(self, ref=None, create=False):
        try:
            info = self.api.repo_info(**self.ids, revision=ref)
        except RepositoryNotFoundError:
            if not create:
                raise
            self.api.create_repo(**self.ids, private=True, exist_ok=False)
            info = self.api.repo_info(**self.ids)
        require(
            info.private is True and info.id.lower() == self.repo.lower(),
            f"Expected private repo {self.repo}, refusing transfer",
        )
        require(re.fullmatch("[0-9a-f]{40}", info.sha or ""), "Expected a Hub commit ID")
        return info.sha

    def metadata(self, rev, paths):
        return {
            f.path: f for f in self.api.get_paths_info(**self.ids, paths=list(paths), revision=rev)
        }

    def _commit(self, files, digests, rev):
        # Another node may have updated a different directory during this upload.
        # Advance the parent only when overlapping objects remain byte-identical.
        for attempt in range(4):
            present = self.metadata(rev, files)
            for name, item in present.items():
                require(
                    same_file(item, files[name], digests[name]),
                    f"Conflicting remote file {name}. Keep the prior run and choose a new run ID.",
                )
            missing = [
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
                for k, v in files.items()
                if k not in present
            ]
            if not missing:
                return rev
            try:
                commit = self.api.create_commit(
                    **self.ids,
                    operations=missing,
                    commit_message=f"F3 {len(missing)} verified files",
                    parent_commit=rev,
                    num_threads=3,
                )
            except HfHubHTTPError as e:
                if getattr(e.response, "status_code", None) not in (409, 412) or attempt == 3:
                    raise
                time.sleep(1 + attempt)
                rev = self.revision()
                continue
            rev = commit.oid
            stored = self.metadata(rev, files)
            require(
                stored.keys() == files.keys()
                and all(same_file(stored[k], v, digests[k]) for k, v in files.items()),
                "Hub content verification failed",
            )
            return rev

    def publish(self, files, marker, content):
        # Commit the release marker last. Incomplete uploads cannot be collected.
        require(marker not in files and isinstance(content, bytes), "Bad release marker")
        for name in [*files, marker]:
            safe_name(name)
        rev = self.revision()
        current = self.metadata(rev, [marker])
        if current:
            require(
                same_file(current[marker], content, sha(content)), f"Run already sealed: {marker}"
            )
        names = sorted(files)
        for i in range(0, len(names), 64):
            part = {k: files[k] for k in names[i : i + 64]}
            if current:
                stored = self.metadata(rev, part)
                require(
                    stored.keys() == part.keys()
                    and all(same_file(stored[k], v, sha(v)) for k, v in part.items()),
                    "Sealed files missing or modified",
                )
            else:
                rev = self._commit(part, {k: sha(v) for k, v in part.items()}, rev)
        return self._commit({marker: content}, {marker: sha(content)}, rev)

    def fetch(self, rev, name, dest):
        return Path(
            hf_hub_download(**self.ids, filename=safe_name(name), revision=rev, local_dir=dest)
        ).read_bytes()

    def pull(self, rev, hashes, dest):
        for k in hashes:
            safe_name(k)
        snapshot_download(
            **self.ids, revision=rev, local_dir=dest, allow_patterns=list(hashes), max_workers=3
        )
        for k, digest in hashes.items():
            require(sha(dest / k) == digest, f"Checksum mismatch for {k}")
