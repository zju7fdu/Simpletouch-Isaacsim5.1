"""Pair two independent F3 hosts using immutable inputs and endpoint receipts."""

import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys

from hub_io import INDEX, PrivateRepo, index_files, inspect_inputs, require, sha
from schedule import ROLES, WORLD

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".work"
LAUNCHER = ROOT / "tools" / "f3_start.sh"
SUMMARY = (
    "REPORT.md",
    "comparison.json",
    "windows.csv",
    "edges.csv",
    "generated_edges.csv",
    "yaw.csv",
)
BASE_ROLES = ("pair-a", "pair-b")
EVIDENCE = ("audit.json", "manifest.sha256", *(f"check{i}.json" for i in range(WORLD)))


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def commit():
    env = dict(os.environ)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, env=env
    ).strip()


def repos(owner):
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", owner or ""),
        "Set HF_OWNER to the private Hub namespace",
    )
    return owner + "/SimpleTouch-F3-inputs", owner + "/SimpleTouch-F3-runs"


def package_launcher(owner, revision):
    # Only embed validated, non-secret identifiers. Credentials stay on the workers.
    repos(owner)
    code = commit()
    require(all(re.fullmatch(r"[0-9a-f]{40}", v) for v in (code, revision)), "Invalid release IDs")
    binds = f"export HF_OWNER={owner} F3_CODE={code} F3_INPUT_REV={revision}"
    template = LAUNCHER.read_text()
    require(template.count("# F3_RELEASE_CONFIG") == 1, "Unexpected launcher template")
    tmp = CACHE / "start-f3.tmp"
    tmp.write_text(template.replace("# F3_RELEASE_CONFIG", binds))
    script = CACHE / "start-f3.sh"
    tmp.replace(script)
    print("Worker launcher (no credentials):", script)
    return script


def publish_inputs(folder):
    dataset, model = repos(os.getenv("HF_OWNER"))
    files, raw = inspect_inputs(folder)
    inputs = PrivateRepo(dataset, "dataset")
    inputs.revision(create=True)
    PrivateRepo(model, "model").revision(create=True)
    revision = inputs.publish(files, INDEX, raw)
    print("Keep this revision for BOTH nodes:")
    print("export HF_OWNER=" + os.environ["HF_OWNER"] + " F3_INPUT_REV=" + revision + " ST_GPUS=8")
    print("export F3_CODE=" + commit())
    package_launcher(os.environ["HF_OWNER"], revision)


def config(new=False):
    path = CACHE / "job.json"
    known = read(path) if path.is_file() else {}
    owner = os.getenv("HF_OWNER", known.get("owner"))
    dataset, model = repos(owner)
    run = os.getenv("F3_RUN", known.get("run", ""))
    rev = os.getenv("F3_INPUT_REV", known.get("revision", ""))
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run), "Set F3_RUN to a unique run name")
    require(re.fullmatch("[a-f0-9]{40}", rev), "Set F3_INPUT_REV to the full Hub commit ID")
    job = dict(
        owner=owner, inputs=dataset, outputs=model, revision=rev, run=run, git=commit(), world=WORLD
    )
    if known:
        require(job == known, "Code, data, world or run changed. Use a separate checkout.")
    elif new:
        require(not (ROOT / "results").exists(), "Start from a clean clone")
    else:
        raise RuntimeError("Run bash f3/cloud.sh prepare first")
    return job


def prepare():
    job = config(True)
    repo = PrivateRepo(job["inputs"], "dataset")
    rev = job["revision"]
    require(repo.revision(rev) == rev, "Input revision changed")
    PrivateRepo(job["outputs"], "model").revision()
    stage = CACHE / "release"
    index = repo.fetch(rev, INDEX, stage)
    files = index_files(index)
    dest = ROOT / "inputs"
    if not dest.exists():
        repo.pull(rev, files, stage)
        (stage / "inputs").rename(dest)
    _, verified = inspect_inputs(dest)
    require(index == verified, "Mixed input release")
    (CACHE / "job.json").write_bytes(encode(job))
    print("Ready for setup", job)


def paths(role):
    from receipts import outputs

    if role in ("main", "full"):
        return set(SUMMARY)
    return set(EVIDENCE) | {
        f"results/{name}/{file}"
        for name in ROLES[role]
        for file in [*outputs(name), "complete.json"]
    }


def check_results(role, evidence):
    from receipts import verify

    common = None
    for mode in ROLES[role]:
        sig = verify(ROOT / "results" / mode)
        require(sig["world"] == WORLD and sig["global_batch"] == 8, "Wrong world or batch")
        require(common is None or common == sig, "Signatures disagree")
        common = sig
    for i in range(WORLD):
        obj = read(evidence / f"check{i}.json")
        require(
            obj["updates"] == 0
            and obj["hardware"]["index"] == i
            and obj["signature"] == dict(common, method="check", steps=0, aux=0.01),
            f"Preflight mismatch on rank {i}",
        )
    return common


class Run:
    def __init__(self):
        self.job = config()
        self.repo = PrivateRepo(self.job["outputs"], "model")
        self.rev = self.repo.revision()
        self.prefix = "runs/" + self.job["run"] + "/"
        self.stage = CACHE / ("incoming-" + self.rev)

    def seal(self, role, sources, parents):
        require(set(sources) == paths(role), "Unexpected files in export")
        root = self.prefix + role + "/"
        record = dict(
            job=self.job, role=role, files={k: sha(v) for k, v in sources.items()}, parents=parents
        )
        rev = self.repo.publish(
            {root + k: v for k, v in sources.items()}, root + "receipt.json", encode(record)
        )
        print(f"Verified {self.job['outputs']} @ {rev} : {root}receipt.json")

    def receipt(self, role, parents=None):
        raw = self.repo.fetch(self.rev, self.prefix + role + "/receipt.json", self.stage)
        r = json.loads(raw)
        require(r["job"] == self.job and r["role"] == role, "Mixed jobs, code, data or world")
        require(
            set(r["files"]) == paths(role)
            and all(re.fullmatch("[a-f0-9]{64}", x) for x in r["files"].values()),
            "Wrong release inventory",
        )
        if parents is not None:
            require(r["parents"] == parents, "Summary does not refer to these exact endpoints")
        return r["files"], sha(raw)

    def restore(self, roles, require_main):
        # Resolve every contribution against one output commit. Never unpickle Hub weights.
        signatures = []
        refs = {}
        main_ref = {}
        for role in roles:
            if role.startswith("control-"):
                require(main_ref, "Missing main release")
            root = self.prefix + role + "/"
            hashes, refs[role] = self.receipt(role, main_ref if role.startswith("control-") else {})
            incoming = self.stage / root
            needed = {}
            for name, h in hashes.items():
                local = ROOT / name
                if name.startswith("results/") and local.parent.exists():
                    require(
                        sha(local) == h, f"Existing local file differs from sealed endpoint: {name}"
                    )
                else:
                    needed[root + name] = h
            self.repo.pull(self.rev, needed, self.stage)
            for f in ("manifest.sha256", "audit.json"):
                require(sha(ROOT / f) == hashes[f], "Local audit or code manifest differs")
            for mode in ROLES[role]:
                dest = ROOT / "results" / mode
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    (incoming / "results" / mode).rename(dest)
            signatures.append(check_results(role, incoming))
            if role == "pair-b" and require_main:
                summary, main_ref["main"] = self.receipt("main", refs.copy())
                self.repo.pull(
                    self.rev, {self.prefix + "main/" + n: h for n, h in summary.items()}, self.stage
                )
        require(
            all(x == signatures[0] for x in signatures),
            "Hardware or training protocol differs between hosts",
        )
        return refs, main_ref

    def next_action(self, role):
        """Retry a transfer without spending any additional training steps."""
        require(role in BASE_ROLES, "Automatic mode only covers the primary pair")
        marker = self.prefix + role + "/receipt.json"
        if self.repo.metadata(self.rev, [marker]):
            self.receipt(role, {})
            return "uploaded"
        if all((ROOT / "results" / mode / "complete.json").is_file() for mode in ROLES[role]):
            # send() rechecks the claim, signatures, hashes and all step numbers.
            return "send"
        return "train"

    def collect_ready(self):
        """Let the last finisher collect. A simultaneous second publish is write-once."""
        markers = {r: self.prefix + r + "/receipt.json" for r in (*BASE_ROLES, "main")}
        present = self.repo.metadata(self.rev, markers.values())
        pending = [r for r in BASE_ROLES if markers[r] not in present]
        if pending:
            require(markers["main"] not in present, "Main exists with missing source receipts")
            print("Upload complete. Report pending:", ", ".join(pending))
            return
        if markers["main"] in present:
            refs = {r: self.receipt(r, {})[1] for r in BASE_ROLES}
            summary, _ = self.receipt("main", refs)
            self.repo.pull(
                self.rev, {self.prefix + "main/" + n: h for n, h in summary.items()}, self.stage
            )
            print("Verified existing report", self.job["outputs"], self.rev, markers["main"])
            return
        self.collect(False)

    def before(self, role):
        marker = self.prefix + role + "/receipt.json"
        require(
            not self.repo.metadata(self.rev, [marker]),
            "Role already uploaded. Use collect or finish.",
        )
        if role.startswith("control-"):
            self.restore(BASE_ROLES, True)
        if all((ROOT / "results" / m / "complete.json").is_file() for m in ROLES[role]):
            raise RuntimeError(f"Local endpoints ready. Use bash f3/cloud.sh send {role}")
        # A write check also prevents a second clone from starting the same role.
        claim = CACHE / (role + ".json")
        if not claim.exists():
            claim.write_bytes(encode(dict(job=self.job, role=role, instance=secrets.token_hex(16))))
        self.repo.publish({}, self.prefix + "job.json", encode(self.job))
        self.repo.publish({}, self.prefix + role + "/start.json", claim.read_bytes())

    def send(self, role):
        claim = self.repo.fetch(self.rev, self.prefix + role + "/start.json", self.stage)
        require(claim == (CACHE / (role + ".json")).read_bytes(), "Use the original job directory")
        parent = {}
        if role.startswith("control-"):
            _, parent["main"] = self.receipt("main")
        evidence = CACHE / ("proof-" + role)
        evidence.mkdir(exist_ok=True)
        for f in EVIDENCE:
            dest = evidence / f
            if not dest.exists():
                tmp = dest.with_suffix(".tmp")
                shutil.copyfile(ROOT / f, tmp)
                tmp.replace(dest)
        check_results(role, evidence)
        self.seal(
            role,
            {name: (evidence if name in EVIDENCE else ROOT) / name for name in paths(role)},
            parent,
        )

    def collect(self, full):
        from report import build

        target = "full" if full else "main"
        refs, _ = self.restore(tuple(ROLES) if full else BASE_ROLES, full)
        folder = ROOT / "results"
        if not full:
            require(
                not any((folder / k / "complete.json").exists() for k in ("time", "action_only")),
                "Use finish after both controls",
            )
        build(folder)
        self.seal(target, {n: folder / n for n in SUMMARY}, refs)


def main(command, *args):
    require(__debug__ and sys.version_info[:2] == (3, 11), "Use Python 3.11 without -O")
    if command == "verify-inputs":
        inspect_inputs(Path(args[0]))
    elif command == "publish-inputs":
        publish_inputs(Path(args[0]))
    elif command == "package":
        package_launcher(os.getenv("HF_OWNER"), os.getenv("F3_INPUT_REV", ""))
    elif command == "prepare":
        prepare()
    elif command == "next":
        (role,) = args
        print(Run().next_action(role))
    elif command == "collect-ready":
        Run().collect_ready()
    elif command in ("before", "send"):
        (role,) = args
        require(role in ROLES, "Invalid role")
        getattr(Run(), command)(role)
    elif command in ("collect", "finish"):
        Run().collect(command == "finish")
    else:
        raise ValueError(command)


if __name__ == "__main__":
    main(*sys.argv[1:])
