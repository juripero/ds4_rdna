"""Tests for DSpark /proc/self/maps normalization, fallback, and install_vllm.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vllm_expert_cache.draft_residency import _extract_hip_library_paths

PKG_ROOT = Path(__file__).resolve().parents[1]


class TestDSparkAndInstaller(unittest.TestCase):
    def test_extract_hip_library_paths_normalizes_symlinks_and_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / "libamdhip64.so.6.4.0"
            real.write_bytes(b"")
            link = Path(td) / "libamdhip64.so"
            link.symlink_to(real)
            maps = "\n".join(
                [
                    f"7f000000-7f001000 r-xp 00000000 08:01 1 {real}",
                    f"7f002000-7f003000 r--p 00001000 08:01 1 {link}",
                    f"7f004000-7f005000 rw-p 00002000 08:01 1 {real} (deleted)",
                    "7f006000-7f007000 r-xp 00000000 08:01 2 /usr/lib/libc.so.6",
                ]
            )
            paths = _extract_hip_library_paths(maps)
            self.assertEqual(paths, {os.path.realpath(real)})

    def test_dspark_utils_guards_missing_plugin_import(self):
        for rel in (
            "integration/vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
            "integration/v0.34.0/vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
            "integration/v0.35.0/vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
        ):
            text = (PKG_ROOT / rel).read_text()
            self.assertIn("except ModuleNotFoundError as exc:", text)
            self.assertIn('if exc.name == "vllm_expert_cache":', text)

    def test_installer_dry_run_apply_and_repeat_apply(self):
        with tempfile.TemporaryDirectory() as td:
            vllm_root = Path(td)
            model_rel = Path("vllm/models/deepseek_v41/amd/model.py")
            draft_rel = Path("vllm/v1/worker/gpu/spec_decode/dspark/utils.py")
            (vllm_root / model_rel).parent.mkdir(parents=True, exist_ok=True)
            (vllm_root / draft_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PKG_ROOT / "integration" / model_rel, vllm_root / model_rel)
            shutil.copy2(PKG_ROOT / "integration" / draft_rel, vllm_root / draft_rel)

            res = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(vllm_root)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("already installed", res.stdout)

            # Corrupt one file to ensure unreviewed vLLM revisions are rejected.
            (vllm_root / draft_rel).write_text("# modified unreviewed revision\n")
            bad = subprocess.run(
                [sys.executable, str(PKG_ROOT / "install_vllm.py"), "--vllm-root", str(vllm_root)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
