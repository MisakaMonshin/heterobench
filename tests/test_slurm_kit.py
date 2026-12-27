"""Offline compatibility and deployment safeguards."""

import ast
import codecs
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from heterobench.probe import run_probe
from heterobench.runner import _configure_threads, _cuda_autocast, _sync_if_needed, run_benchmark
from heterobench.schema import ProbeReport

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "deploy" / "slurm"


class PreflightTests(unittest.TestCase):
    def test_job_shell_guards(self):
        job = (KIT / "job_env.sh").read_text(encoding="utf-8")
        init = "type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true"
        self.assertLess(job.index(init), job.index("module load"))
        for name, prefix in (("launcher", ""), ("module_names", "module load ")):
            expansion = '"${' + name + '[@]}"'
            guard = "if (( ${#" + name + "[@]} > 0 )); then"
            self.assertEqual(job.count(expansion), 1)
            block = job.split(guard, 1)[1].split("\n    else", 1)[0]
            self.assertIn(prefix + expansion, block.split("\n        fi", 1)[0])
        self.assertIn('else\n        env "$@"', job)
        self.assertIn("singularity exec --help", job)

    def test_sync_shell_guards(self):
        sync = (KIT / "sync_and_submit.sh").read_text(encoding="utf-8")
        self.assertIn('export MSYS2_ARG_CONV_EXCL="*"', sync.split("push_code()")[0])
        self.assertIn("local excludes=(--exclude=", sync)
        self.assertIn('tar -czf - "${excludes[@]}" "${files[@]}"', sync)
        pull = sync.split("pull_json()", 1)[1].split("submit_plan()", 1)[0]
        self.assertIn("[ -d '$dest/results/raw' ]", pull)
        self.assertIn("find . -type f -name '*.json' -print -quit", pull)
        self.assertIn("No JSON files yet", pull)
        self.assertLess(pull.index("return 0"), pull.index("tar -czf"))
        plan = sync.split("submit_plan()", 1)[1]
        self.assertIn("if [[ -n ${!key:-} ]]; then\n            printf 'export ", plan)

    def test_slurm_files(self):
        forbidden = re.compile(
            r"(?im)^\s*#SBATCH\s+(?:--(?:account|partition|gres|hint)|-[ApG])"
            r"|-----BEGIN .*PRIVATE KEY|[\w.-]+@[\w.-]+|(?:/home/|/Users/|[a-z]:\\Users\\)"
            r"|\b(?:\d{1,3}\.){3}\d{1,3}\b|^\s*ssh\s+(?:-p\s*\d+|[a-z0-9_][\w.-]*\s+)"
            r"|^\s*(?:export\s+)?HETEROBENCH_\w*(?:SSH_ALIAS|REMOTE_DIR|ACCOUNT|PARTITION)="
            r"(?!''\s*$|\"\"\s*$|\$)"
        )
        for path in KIT.rglob("*"):
            if path.suffix not in (".sh", ".sbatch") and path.name != ".env.example":
                continue
            with self.subTest(file=path.name):
                data = path.read_bytes()
                self.assertNotIn(b"\r", data)
                self.assertFalse(data.startswith(codecs.BOM_UTF8))
                self.assertTrue(data.endswith(b"\n"))
                self.assertNotRegex(data.decode("utf-8"), forbidden)

    def test_env_contract(self):
        template = (KIT / ".env.example").read_text(encoding="utf-8")
        keys = set(re.findall(r"^HETEROBENCH_(\w+)=", template, re.M))
        shared = "WEIGHTS_SOURCE WEIGHTS_DIR EXTRA_PRECISION SSH_ALIAS REMOTE_DIR SLURM_ACCOUNT TORCH_MODULE PYTHON_BIN"
        required = set(shared.split()) | {"DCU_CONTAINER_IMAGE", "DCU_GRES", "CPU_HINT"}
        for side in ("DCU", "CPU"):
            fields = "SSH_ALIAS REMOTE_DIR SLURM_ACCOUNT PARTITION MODULES VENV_ACTIVATE PYTHON_BIN"
            required.update(f"{side}_{key}" for key in fields.split())
            self.assertIn(f"HETEROBENCH_{side}_PYTHON_BIN=python3", template)
        self.assertIn("HETEROBENCH_DCU_GRES=dcu:1", template)
        self.assertFalse(required - keys, required - keys)

    def test_python310_subset(self):
        forbidden = {"typing.Self", "datetime.UTC", "itertools.batched", "enum.StrEnum",
                     "typing.override", "typing.LiteralString", "typing.TypeVarTuple",
                     "typing.Never", "typing.assert_never", "typing.Unpack",
                     "asyncio.TaskGroup", "math.sumprod", "pathlib.Path.walk"}
        names = {"ExceptionGroup", "BaseExceptionGroup", "tomllib"}
        for folder in (ROOT / "src" / "heterobench", ROOT / "tests"):
            for path in folder.rglob("*.py"):
                tree = ast.parse(path.read_bytes(), filename=str(path), feature_version=(3, 10))
                aliases = {}
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        prefix = node.module + "." if isinstance(node, ast.ImportFrom) and node.module else ""
                        for item in node.names:
                            aliases[item.asname or item.name] = prefix + item.name
                            self.assertNotIn(prefix + item.name, forbidden, path)
                            self.assertNotIn((prefix + item.name).split(".")[0], names, path)
                    elif isinstance(node, ast.Name):
                        self.assertNotIn(node.id, names, path)
                    elif isinstance(node, ast.Attribute):
                        self.assertNotIn(node.attr, names, path)
                        if isinstance(node.value, ast.Name):
                            base = node.value.id
                            self.assertNotIn(f"{aliases.get(base, base)}.{node.attr}", forbidden, path)

    def test_broken_hip_apis(self):
        torch = MagicMock(__version__="2.1")
        torch.cuda.device_count.return_value = 1
        torch.cuda.is_bf16_supported.side_effect = RuntimeError("private diagnostic")
        torch.cuda.get_device_properties.side_effect = AttributeError()
        torch.ones.side_effect = [MagicMock(), MagicMock(), RuntimeError(), NotImplementedError()]
        with patch.dict(sys.modules, torch=torch), patch.dict(
            os.environ, DTK_VERSION="5.1", ROCM_PATH="/custom/private"
        ), patch("heterobench.probe._detect_smi_versions", return_value={}):
            report = run_probe()
        torch.cuda.is_bf16_supported.assert_called_once_with()
        self.assertIsNone(report.bf16_supported)
        self.assertEqual(report.smoke, {"fp32": "PASS", "fp16": "UNSUPPORTED", "bf16": "UNSUPPORTED"})
        self.assertEqual(report.stop_rule, "STOP_AT_EAGER_FP32")
        self.assertEqual(report.probe_errors, {
            "bf16_supported": "RuntimeError", "device_properties": "AttributeError",
            "fp16": "RuntimeError", "bf16": "NotImplementedError",
        })
        self.assertEqual(report.dtk_version, "5.1")
        self.assertNotIn("private", str(report.to_dict()))
        self.assertEqual(ProbeReport.from_dict(report.to_dict()), report)

    def test_initialized_thread_pool(self):
        torch = Mock()
        torch.set_num_interop_threads.side_effect = RuntimeError()
        _configure_threads(torch, 8)
        torch.set_num_threads.assert_called_once_with(8)
        torch.set_num_interop_threads.assert_called_once_with(1)
        torch.set_num_threads.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            _configure_threads(torch, 16)

    def test_zero_warmup_without_bf16(self):
        torch = MagicMock()
        del torch.bfloat16
        torch.cuda.max_memory_allocated.return_value = 1024
        with patch.dict(sys.modules, torch=torch), \
                patch("heterobench.runner.run_probe", return_value=ProbeReport()), \
                patch("heterobench.runner.build_minilm_torch"), \
                patch("heterobench.runner.build_torch_inputs", return_value=()), \
                patch("heterobench.runner._flatten_output", return_value=[1.0]):
            for backend in ("cpu", "dcu"):
                run = run_benchmark(
                    backend=backend, model="minilm", batches=[1], seq_lens=[32],
                    threads=[1, 8] if backend == "cpu" else [1],
                    precisions=["fp32"] if backend == "cpu" else ["fp32", "fp16"],
                    warmup=0, iters=1,
                )
                self.assertEqual(len(run.records), 2)
                self.assertTrue(all(r.parity.allclose_1e4 for r in run.records))
        torch.autocast.assert_called_with("cuda", dtype=torch.float16)
        torch.cuda.synchronize.assert_called()

    def test_cuda_amp_and_sync(self):
        torch = SimpleNamespace(autocast=Mock(), cuda=Mock())
        _cuda_autocast(torch, "fp16")
        torch.autocast.assert_called_once_with("cuda", dtype="fp16")
        del torch.autocast
        _cuda_autocast(torch, "fp16")
        torch.cuda.amp.autocast.assert_called_once_with(dtype="fp16")
        _sync_if_needed(torch, "cpu")
        torch.cuda.synchronize.assert_not_called()
        _sync_if_needed(torch, "cuda")
        torch.cuda.synchronize.assert_called_once_with()


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX Bash")
class SlurmIntegrationTests(unittest.TestCase):
    def test_shell_syntax(self):
        for path in [*KIT.glob("*.sh"), *KIT.glob("*.sbatch")]:
            subprocess.run(["bash", "-n", path], check=True)

    def test_dual_cluster_tar_round_trip(self):
        # Isolate PATH so neither real SSH nor rsync can run in this test.
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            bins = root / "bin"
            bins.mkdir()
            for cmd in ("bash", "dirname", "mkdir", "tar", "gzip", "find", "env"):
                (bins / cmd).symlink_to(shutil.which(cmd))
            for name, body in {
                "ssh": 'export SIDE="$1"\nexec bash -c "$2"',
                "sbatch": 'echo "$SIDE $*"',
                "module": 'echo "module $*"',
                "singularity": 'if [[ $* == "exec --help" ]]; then echo --rocm; else echo "singularity $*"; fi',
                "python-test": 'echo "$ACTIVATED $*"',
            }.items():
                stub = bins / name
                stub.write_text("#!/bin/bash\n" + body + "\n", encoding="utf-8")
                stub.chmod(0o700)
            kit = root / "deploy" / "slurm"
            shutil.copytree(KIT, kit, ignore=shutil.ignore_patterns(".env*"))
            (kit / ".env.local").write_text("# excluded\n", encoding="utf-8")
            src = root / "src" / "heterobench"
            src.mkdir(parents=True)
            (src / "cli.py").touch()
            (src / "debug.log").touch()
            env = {"PATH": str(bins), "HETEROBENCH_CPU_HINT": "nomultithread"}
            for side in ("DCU", "CPU"):
                prefix = "HETEROBENCH_" + side + "_"
                env[prefix + "SSH_ALIAS"] = side
                env[prefix + "REMOTE_DIR"] = str(root / side)
                env[prefix + "SLURM_ACCOUNT"] = side
                env[prefix + "PARTITION"] = side

            def invoke(*args, **settings):
                return subprocess.run(
                    ["bash", kit / "sync_and_submit.sh", *args], cwd=root,
                    env={**env, **settings}, capture_output=True, text=True, timeout=15
                )

            preview = invoke()
            self.assertEqual(preview.returncode, 0, preview.stderr)
            self.assertIn("run_probe_cpu.sbatch", preview.stdout)
            self.assertIn("run_probe_dcu.sbatch", preview.stdout)
            for key, bad in (("CPU_SSH_ALIAS", "-bad"), ("CPU_REMOTE_DIR", "/x/../y"),
                             ("DCU_GRES", "dcu:0"), ("DCU_GRES", "dcu:1 --bad")):
                rejected = invoke("--submit", "bench", **{"HETEROBENCH_" + key: bad})
                self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertFalse((root / "DCU").exists())
            submitted = invoke("--submit", "bench")
            self.assertEqual(submitted.returncode, 0, submitted.stderr)
            self.assertIn("DCU --export=ALL --account=DCU --partition=DCU --gres=dcu:1", submitted.stdout)
            self.assertIn("CPU --export=ALL --account=CPU --partition=CPU --hint=nomultithread", submitted.stdout)
            (root / "CPU/results/raw").mkdir(parents=True)
            (root / "CPU/results/raw/ignored.log").touch()
            empty = invoke("pull")
            self.assertEqual(empty.returncode, 0, empty.stderr)
            self.assertEqual(empty.stdout.count("No JSON files yet"), 2)
            for side in ("DCU", "CPU"):
                dest = root / side
                self.assertTrue((dest / "src/heterobench/cli.py").exists())
                self.assertFalse((dest / "deploy/slurm/.env.local").exists())
                self.assertFalse((dest / "src/heterobench/debug.log").exists())
                raw = dest / "results/raw/1"
                raw.mkdir(parents=True)
                (raw / f"{side}.json").touch()
                (raw / "private.log").touch()
            activation = root / "activate"
            activation.write_text("export ACTIVATED=yes\n", encoding="utf-8")
            for side in ("CPU", "DCU"):
                job = f"deploy/slurm/run_probe_{side.lower()}.sbatch"
                prefix = f"HETEROBENCH_{side}_"
                job_env = {
                    "PATH": str(bins), "SLURM_JOB_ID": "1",
                    prefix + "MODULES": "first second",
                    prefix + "VENV_ACTIVATE": str(activation),
                    prefix + "PYTHON_BIN": "python-test",
                    "HETEROBENCH_DCU_CONTAINER_IMAGE": "test.sif",
                }
                result = subprocess.run(
                    ["bash", job], cwd=root / side, env=job_env,
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("module load first second", result.stdout)
                self.assertIn(f"probe --out results/raw/1/probe_{side.lower()}.json", result.stdout)
                if side == "CPU":
                    self.assertIn("yes -B -m heterobench.cli", result.stdout)
                else:
                    self.assertIn("singularity exec --rocm --bind", result.stdout)
                    self.assertIn("test.sif env PYTHONPATH=src", result.stdout)

            pulled = invoke("pull")
            self.assertEqual(pulled.returncode, 0, pulled.stderr)
            for side in ("DCU", "CPU"):
                local = root / "results/raw" / side.lower() / "1"
                self.assertEqual([p.name for p in local.iterdir()], [f"{side}.json"])
            self.assertIn("Skipping CPU", invoke("pull", HETEROBENCH_CPU_SSH_ALIAS="").stdout)
