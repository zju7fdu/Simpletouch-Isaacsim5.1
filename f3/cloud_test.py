"""Offline Hub integration test, real request types, synthetic files and zero HTTP calls."""

from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.hf_api import RepoFile
from requests import Response

import cloud
import hub_io
from audit import WORK, save
from report_test import fixture


class Memory:
    def __init__(self):
        self.commits = [{}]
        self.private = True
        self.race = True

    @property
    def rev(self):
        return f"{len(self.commits):040x}"

    def repo_info(self, repo_id, revision=None, **kwargs):
        return SimpleNamespace(id=repo_id, private=self.private, sha=revision or self.rev)

    def get_paths_info(self, revision, paths, **kw):
        files = self.commits[int(revision, 16) - 1]
        for path in paths:
            if path in files:
                b = files[path]
                h = hashlib.sha1(f"blob {len(b)}\0".encode() + b, usedforsecurity=False).hexdigest()
                lfs = (
                    dict(size=len(b), pointerSize=128, oid=hub_io.sha(b))
                    if path.endswith(".pt")
                    else None
                )
                yield RepoFile(path=path, size=len(b), oid=h, lfs=lfs)

    def create_commit(self, operations, parent_commit, **kwargs):
        files = self.commits[-1].copy()
        if self.race:
            self.race = False
            files["other-host"] = b"concurrent"
            self.commits.append(files)
            response = Response()
            response.status_code = 412
            raise hub_io.HfHubHTTPError("Concurrent update", response=response)
        assert parent_commit == self.rev
        for op in operations:
            assert op.path_in_repo not in files
            with op.as_file() as f:
                files[op.path_in_repo] = f.read()
        self.commits.append(files)
        return SimpleNamespace(oid=self.rev)

    def download(self, filename, revision, local_dir, **kwargs):
        dest = local_dir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.commits[int(revision, 16) - 1][filename])
        return str(dest)

    def snapshot(self, allow_patterns, **kwargs):
        assert allow_patterns
        for k in allow_patterns:
            self.download(k, **kwargs)


def reject(action):
    try:
        action()
    except (KeyError, RuntimeError, FileNotFoundError):
        return
    raise AssertionError("Invalid release accepted")


@contextmanager
def host(path):
    with patch.object(cloud, "ROOT", path), patch.object(cloud, "CACHE", path / ".work"):
        yield


def node(path):
    path.mkdir()
    with host(path):
        cloud.CACHE.mkdir()
        (cloud.CACHE / "job.json").write_bytes(cloud.encode(cloud.config(True)))
        for name in ("audit.json", "manifest.sha256"):
            shutil.copyfile(WORK / name, path / name)
        (path / "results").mkdir()


def execute(role):
    run = cloud.Run()
    if role in cloud.BASE_ROLES:
        assert run.next_action(role) == "train"
    run.before(role)
    for m in cloud.ROLES[role]:
        fixture(cloud.ROOT / "results", m)
    sig = cloud.read(cloud.ROOT / "results" / m / "complete.json")["signature"]
    for i in range(cloud.WORLD):
        save(
            cloud.ROOT / f"check{i}.json",
            dict(
                updates=0,
                hardware=dict(index=i),
                signature=dict(sig, method="check", steps=0, aux=0.01),
            ),
        )
    if role in cloud.BASE_ROLES:
        assert cloud.Run().next_action(role) == "send"
    cloud.Run().send(role)
    if role in cloud.BASE_ROLES:
        assert cloud.Run().next_action(role) == "uploaded"
    cloud.Run().send(role)  # idempotent upload
    reject(lambda: cloud.Run().before(role))


def test(tmp, hub):
    a, b, c = [tmp / k for k in ("a", "b", "c")]
    for p in (a, b, c):
        node(p)
    with host(a):
        with patch.dict(os.environ, HF_TOKEN="placeholder-secret"):
            launcher = cloud.package_launcher("local", "a" * 40).read_text()
            assert "placeholder-secret" not in launcher and "HF_OWNER=local" in launcher
            assert "F3_INPUT_REV=" + "a" * 40 in launcher and "F3_CODE=" + "b" * 40 in launcher
            reject(lambda: cloud.package_launcher("bad owner", "a" * 40))
            reject(lambda: cloud.package_launcher("local", "main"))
        hub.private = False
        reject(cloud.Run)
        hub.private = True
        with patch.dict(os.environ, F3_INPUT_REV="c" * 40):
            reject(cloud.Run)
        reject(lambda: cloud.Run().before("control-a"))
        reject(lambda: cloud.Run().next_action("control-a"))
        cloud.Run().before("pair-a")
        with host(b):
            reject(lambda: cloud.Run().before("pair-a"))
        execute("pair-a")
        cloud.Run().collect_ready()
        assert "runs/mock/main/receipt.json" not in hub.commits[-1]
        reject(lambda: cloud.Run().collect(False))
    with host(b):
        run = cloud.Run()
        reject(lambda: run.repo.publish({}, run.prefix + "job.json", b"different"))
        execute("pair-b")
    with host(a):
        cloud.Run().collect_ready()
        assert "runs/mock/main/receipt.json" in hub.commits[-1]
        before = hub.rev
        with host(b):
            cloud.Run().collect_ready()
        assert before == hub.rev
        assert (a / "results/early/experts.pt").is_file()
        execute("control-a")
    with host(b):
        execute("control-b")
        cloud.Run().collect(True)
        assert (b / "results/time/experts.pt").is_file()
    files = hub.commits[-1]
    assert "runs/mock/full/receipt.json" in files and "other-host" in files
    assert all("resume-" not in k and ".log" not in k for k in files)
    with host(c):
        files["runs/mock/pair-a/results/late/experts.pt"] = b"corrupt"
        reject(lambda: cloud.Run().collect(False))
        assert not (c / "results/late").exists()
    reject(lambda: hub_io.index_files(b"substituted input manifest"))
    reject(lambda: hub_io.safe_name("results/../private"))


if __name__ == "__main__":
    hub = Memory()
    with (
        TemporaryDirectory() as folder,
        patch.dict(os.environ, HF_OWNER="local", F3_RUN="mock", F3_INPUT_REV="a" * 40),
        patch.object(cloud, "commit", return_value="b" * 40),
        patch.object(hub_io, "HfApi", return_value=hub),
        patch.object(hub_io, "hf_hub_download", hub.download),
        patch.object(hub_io, "snapshot_download", hub.snapshot),
        patch.object(hub_io.time, "sleep"),
        redirect_stdout(io.StringIO()),
    ):
        test(Path(folder), hub)
    print(
        "PASS offline Hub: auto train/send/skip, auto report, controls, conflict retry, idempotence, public/missing/mixed/corrupt rejection"
    )
