"""Offline regression tests using only the checked-in benchmark records."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks"
MOUSE = "genomic-benchmarks-mouse-enhancers"
ENV = {k: v for k, v in os.environ.items() if k != "RAWSCI_DATA"}


def cli(script, *args, check=True):
    return subprocess.run([sys.executable, "-B", ROOT / "rawbench" / script, *args],
                          cwd=ROOT, capture_output=True, env=ENV, text=True, check=check)


def digest(directory):
    return {p.relative_to(directory): (hashlib.sha256(p.read_bytes()).hexdigest(), bool(p.stat().st_mode & 0o111))
            for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def grade(task, path):
    process = subprocess.run(
        [sys.executable, "-B", "-c",
         "import verify,json,sys; from pathlib import Path; print(json.dumps(verify.grade(Path(sys.argv[1]))))",
         path], cwd=task / "tests", text=True, capture_output=True, check=True)
    return json.loads(process.stdout)


class HarborTasks(unittest.TestCase):
    def test_checkout(self):
        rows = list(csv.DictReader(cli("harbor_tasks.py", "list").stdout.splitlines(), delimiter="\t"))
        self.assertEqual(len(rows), 61)
        ready = [r for r in rows if r["status"] == "ready"]
        self.assertEqual(len(ready), 20)
        self.assertTrue(all(r["redistributable"] == "yes" for r in ready))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "registry"
            cli("harbor_tasks.py", "build", "--out", out)
            self.assertEqual({t.name for t in out.iterdir()}, {r["benchmark"] for r in ready})
            for row in ready:
                task = out / row["benchmark"]
                with self.subTest(task=task.name):
                    self.assertEqual(digest(task), digest(TASKS / task.name))
                    self.assertEqual(set(digest(task / "environment")),
                                     {Path("Dockerfile"), Path("inputs/records.jsonl")})
                    lines = (task / "environment/inputs/records.jsonl").read_text().splitlines()
                    records = [json.loads(line) for line in lines]
                    self.assertEqual(len({r["unit"] for r in records}), 40)
                    for r in records:
                        self.assertEqual(set(r), {"unit", "prompt", "attachments"})
                        self.assertEqual(r["attachments"], [])
                        self.assertRegex(r["unit"], "^[a-f0-9]{20}$")
                        self.assertNotRegex(r["prompt"], r"^Unit u\d+:|Do not use tools, code or the internet")
                    score = grade(task, task / "solution/answers.jsonl")
                    self.assertEqual((score["status"], score["reward"]), ("scored", 1))
                    self.assertEqual(grade(task, task / "missing")["reward"], 0)

    def test_hub_manifest_2_1_0(self):
        try:
            from harbor.models.dataset.manifest import DatasetManifest
            from harbor.publisher.packager import Packager
        except ModuleNotFoundError as e:
            if e.name != "harbor":
                raise
            self.skipTest("Harbor is optional for checkout-only tests")

        manifest = DatasetManifest.from_toml_file(ROOT / "hub/2.1.0/dataset.toml")
        self.assertEqual(manifest.dataset.name, "rawsci-bench/rawsci-bench")
        self.assertEqual(manifest.dataset.version, "2.1.0")
        self.assertEqual(len(manifest.tasks), 50)
        original = DatasetManifest.from_toml_file(ROOT / "hub/2.0.0/dataset.toml")
        self.assertEqual(len(original.tasks), 19)
        self.assertLessEqual({(t.name, t.digest) for t in original.tasks},
                             {(t.name, t.digest) for t in manifest.tasks})
        self.assertEqual({ref.short_name for ref in manifest.tasks},
                         {path.parent.name for path in TASKS.glob("*/task.toml")})
        for ref in manifest.tasks:
            task = TASKS / ref.short_name
            with self.subTest(task=task.name):
                self.assertEqual(ref.org, manifest.dataset.org)
                digest, files = Packager.compute_content_hash(task)
                self.assertEqual(ref.digest, "sha256:" + digest)
                for filename in ("LICENSE", "DATA-LICENSE"):
                    original = task / filename
                    if original.exists():
                        copy = task / "tests" / filename
                        self.assertIn(copy, files)
                        self.assertEqual(original.read_bytes(), copy.read_bytes())

    def test_unified_hub_manifest(self):
        try:
            from harbor.models.dataset.manifest import DatasetManifest
            from harbor.models.task.task import Task
        except ModuleNotFoundError as e:
            if e.name != "harbor":
                raise
            self.skipTest("Harbor is optional for checkout-only tests")
        hub = ROOT / "hub"
        manifest = DatasetManifest.from_toml_file(hub / "dataset.toml")
        self.assertEqual(manifest.dataset.name, "rawsci-bench/rawsci-bench")
        self.assertEqual(manifest.dataset.version, "2.2.0")
        public = DatasetManifest.from_toml_file(hub / "2.1.0/dataset.toml")
        private = DatasetManifest.from_toml_file(hub / "byod/dataset.toml")
        refs = public.tasks + private.tasks
        self.assertEqual(len({r.name for r in refs}), 61)
        self.assertCountEqual([(r.name, r.digest) for r in manifest.tasks],
                              [(r.name, r.digest) for r in refs])
        with (ROOT / "data/tests.csv").open() as f:
            self.assertCountEqual([r.short_name for r in manifest.tasks],
                                  [r["test"] for r in csv.DictReader(f)])
        units = 0
        for ref in manifest.tasks:
            root = hub / "byod" if ref in private.tasks else TASKS
            config = Task(root / ref.short_name).config
            units += config.metadata["units"]
            self.assertEqual(config.metadata["simulated_source"], ref.short_name == "w3-stargazer-easy")
        self.assertEqual(units, 2390)

    def test_oracle_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["byod.py", "oracle", "--local", tmp]
            for flags, message in [
                ([], "required"),
                (["--all", "--task", "w6-tape"], "not allowed"),
                (["--all", "-n", "0"], "Concurrency must be positive"),
                (["--all"], "w8-isic2018-task3"),
                (["--task", "w6-tape"], "Missing prepared tasks"),
                (["--task", MOUSE], "Unknown BYOD task"),
            ]:
                with self.subTest(flags=flags):
                    run = cli(*args, *flags, check=False)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(message, run.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_public_set(self):
        rows = list(csv.DictReader(cli("harbor_tasks.py", "list").stdout.splitlines(), delimiter="\t"))
        public = {r["benchmark"] for r in rows if r["redistributable"] == "yes"}
        with (ROOT / "benchmarks/REBUILD.tsv").open() as src:
            recipes = list(csv.DictReader(src, delimiter="\t"))
        self.assertEqual(len(public), 50)
        self.assertEqual({r["benchmark"] for r in recipes}, {r["benchmark"] for r in rows} - public)
        self.assertEqual(sum(len(json.loads(r["inputs"])) for r in recipes), 119)
        self.assertEqual(public, {d.name for d in TASKS.iterdir() if d.is_dir()})
        counts = {"w6-moleculeace-ar": 32, "w3-stargazer-easy": 20}
        images = 0
        for name in sorted(public):
            with self.subTest(task=name):
                task = TASKS / name
                inputs = task / "environment/inputs"
                records = [json.loads(line) for line in (inputs / "records.jsonl").read_text().splitlines()]
                answers = [json.loads(line) for line in (task / "solution/answers.jsonl").read_text().splitlines()]
                keys = json.loads((task / "tests/private.json").read_text())
                self.assertEqual(keys["simulated_source"], name == "w3-stargazer-easy")
                self.assertEqual(len(records), counts.get(name, 40))
                self.assertEqual(len(answers), len(records))
                self.assertEqual(len(keys["ids"]), len(records))
                self.assertEqual({r["unit"] for r in records}, set(keys["ids"]))
                self.assertEqual({r["unit"] for r in answers}, set(keys["ids"]))
                attachments = {p for r in records for p in r["attachments"]}
                if attachments:
                    images += 1
                    self.assertIn("Pillow==", (task / "environment/Dockerfile").read_text())
                for r in records:
                    self.assertRegex(r["unit"], "^[a-f0-9]{20}$")
                    self.assertNotRegex(r["prompt"], r"^Unit u\d+:")
                self.assertEqual({p.name for p in inputs.iterdir()},
                                 {"records.jsonl"} | {Path(a).name for a in attachments})
                for a in attachments:
                    self.assertEqual(Path(a).parent, Path("/app/inputs"))
                    self.assertEqual(hashlib.sha256((inputs / Path(a).name).read_bytes()).hexdigest(),
                                     Path(a).stem)
        self.assertEqual(images, 8)

    def test_public_build_requires_all_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tasks"
            run = cli("harbor_tasks.py", "build", "--public", "--out", out, check=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("needs archive", run.stderr)
            self.assertFalse(out.exists())
            run = cli("harbor_tasks.py", "build", "--public", "--task", "w6-tape", "--out", out, check=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())
            self.assertIn("RAWSCI_DATA", cli("rebuild_local.py", "--task", "w6-tape", check=False).stderr)

    def test_flusight_baseline(self):
        task = TASKS / "w6-flusight"
        spec = json.loads((task / "tests/private.json").read_text())
        rows = []
        for token, uid in spec["ids"].items():
            quantiles = spec["units"][uid]["meta"]["baseline_quantiles"]
            rows.append(json.dumps({"unit": token, "answer": f"ANSWER:\n{quantiles}\nEND"}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            path.write_text("\n".join(rows))
            result = grade(task, path)
            self.assertEqual(result["score"], 1)
            self.assertEqual(result["reward"], 0)

    def test_byod_inputs(self):
        with (ROOT / "benchmarks/REBUILD.tsv").open() as f:
            frozen = {r["benchmark"]: {i["path"]: i["sha256"] for i in json.loads(r["inputs"])}
                      for r in csv.DictReader(f, delimiter="\t")}
        with (ROOT / "benchmarks/BYOD.tsv").open() as f:
            inputs = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(inputs), 62)
        self.assertEqual(len({(i["benchmark"], i["path"]) for i in inputs}), 62)
        self.assertEqual(set(frozen), {i["benchmark"] for i in inputs})
        for item in inputs:
            t, path = item["benchmark"], item["path"]
            self.assertIn(path, frozen[t])
            if path == "source/massive-files.html":
                self.assertEqual(item["check"], "massive-index")
            else:
                self.assertEqual(item["check"], "sha256")
                self.assertEqual(item["sha256"], frozen[t][path])
                self.assertGreater(int(item["bytes"]), 0)
        tape = json.loads(cli("byod.py", "sources", "--task", "w6-tape").stdout)
        self.assertEqual(tape["inputs"], [i for i in inputs if i["benchmark"] == "w6-tape"])
        self.assertNotEqual(cli("byod.py", "sources", "--task", MOUSE, check=False).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "w6-tape" / tape["inputs"][0]["path"]
            source.parent.mkdir(parents=True)
            source.write_bytes(b"truncated")
            result = cli("byod.py", "download", "--task", "w6-tape", "--sources", tmp, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Size mismatch", result.stderr)
            self.assertEqual(source.read_bytes(), b"truncated")

    def test_byod_manifest(self):
        try:
            from harbor.models.dataset.manifest import DatasetManifest
            from harbor.models.task.task import Task
            from harbor.publisher.packager import Packager
        except ModuleNotFoundError as e:
            if e.name != "harbor":
                raise
            self.skipTest("Harbor is optional for checkout-only tests")
        hub = ROOT / "hub/byod"
        manifest = DatasetManifest.from_toml_file(hub / "dataset.toml")
        self.assertEqual(manifest.dataset.name, "rawsci-bench/rawsci-bench-byod")
        with (ROOT / "benchmarks/REBUILD.tsv").open() as f:
            local = {r["benchmark"] for r in csv.DictReader(f, delimiter="\t")}
        self.assertEqual({r.short_name for r in manifest.tasks}, local)
        self.assertEqual(len(manifest.tasks), 11)
        total = 0
        for ref in manifest.tasks:
            folder = hub / ref.short_name
            self.assertTrue(Task.is_valid_dir(folder))
            digest, files = Packager.compute_content_hash(folder)
            self.assertEqual("sha256:" + digest, ref.digest)
            self.assertEqual({p.relative_to(folder).as_posix() for p in files}, {
                "task.toml", "instruction.md", "README.md", "solution/solve.sh",
                "environment/docker-compose.yaml", "tests/docker-compose.yaml"})
            config = Task(folder).config
            total += config.metadata["units"]
            self.assertTrue(config.metadata["requires_local_data"])
            self.assertNotEqual(config.metadata["redistributable"], "yes")
            self.assertFalse(config.environment.env)
            self.assertFalse(config.verifier.env)
            self.assertEqual(set(config.solution.env), {"RAWSCI_REFERENCE"})
            for role, spec, subdir in (("agent", config.environment, "environment"),
                                       ("verifier", config.verifier.environment, "tests")):
                self.assertEqual(spec.docker_image,
                                 f"localhost/rawsci-bench/{ref.short_name}-{role}:{manifest.dataset.version}")
                self.assertIn("pull_policy: never", (folder / subdir / "docker-compose.yaml").read_text())
        self.assertEqual(total, 418)

    def test_invalid_and_partial_submissions(self):
        task = TASKS / MOUSE
        lines = (task / "solution/answers.jsonl").read_text().splitlines()
        first = json.loads(lines[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            for bad in ("", "[]", "{", lines[1], '{"unit":"unknown","answer":"bad"}',
                        '{"unit":"bad",' + lines[0][1:], json.dumps(dict(first, extra=0)),
                        json.dumps(dict(first, answer="")), json.dumps(dict(first, answer="ANSWER: ???"))):
                path.write_text("\n".join([bad, *lines[1:]]))
                score = grade(task, path)
                self.assertEqual((score["status"], score["reward"]), ("invalid_submission", 0))
            labels = {json.loads(line)["answer"] for line in lines}
            other, = labels - {first["answer"]}
            lines[0] = json.dumps(dict(first, answer=other))
            path.write_text("\n".join(reversed(lines)))
            score = grade(task, path)
            self.assertAlmostEqual(score["score"], 39 / 40)
            self.assertAlmostEqual(score["reward"], 0.95)

    def test_lower_is_better(self):
        task = TASKS / "w9-tdc-lipophilicity"
        rows = [json.loads(s) for s in (task / "solution/answers.jsonl").read_text().splitlines()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.jsonl"
            for row in rows:
                row["answer"] = f"ANSWER: {float(row['answer'].split()[-1]) + 0.25}"
            path.write_text("\n".join(map(json.dumps, rows)))
            score = grade(task, path)
            self.assertAlmostEqual(score["score"], 0.25)
            self.assertAlmostEqual(score["reward"], 1 - 0.25 / score["baseline"])

    def test_removed_view_and_direct_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "generated"
            cli("harbor_tasks.py", "build", "--task", MOUSE, "--view", "record_removed", "--out", out)
            task = out / (MOUSE + "-record-removed")
            self.assertEqual(grade(task, task / "solution/answers.jsonl")["reward"], 1)
            self.assertNotRegex((task / "environment/inputs/records.jsonl").read_text(), "[ACGT]{40}")
            self.assertNotEqual(cli("harbor_tasks.py", "build", "--out", out, check=False).returncode, 0)
            path = Path(tmp) / "prompts.jsonl"
            cli("evaluate.py", "prompts", ROOT / "benchmarks/tasks" / MOUSE, "--out", path)
            prompts = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len({(p["unit"], p["view"]) for p in prompts}), 80)
            self.assertTrue(all("Do not use tools" in p["prompt"] for p in prompts))
            self.assertTrue(all(not re.match(r"u\d+$", p["unit"]) for p in prompts))

    def test_scoring_dependencies_are_in_the_verifier_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            name = "w3-bh-hte-ood"
            cli("harbor_tasks.py", "build", "--task", name, "--out", out)
            tests = out / name / "tests"
            self.assertIn("COPY . /tests/", (tests / "Dockerfile").read_text())
            self.assertTrue((tests / "test.sh").is_file())
            self.assertTrue((tests / "conversion/scorer.py").is_file())
            self.assertTrue((tests / "requirements.txt").is_file())
            self.assertEqual(set(digest(out / name / "environment")),
                             {Path("Dockerfile"), Path("inputs/records.jsonl")})

    def test_restricted_task_requires_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tasks"
            run = cli("harbor_tasks.py", "build", "--task", "w6-tape", "--out", out, check=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("REBUILD.tsv", run.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
