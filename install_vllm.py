"""Install the Full Fusion DeepSeek-V4.1 RDNA4 + Paged-Experts integration into vLLM."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = Path("vllm/models/deepseek_v41/amd/model.py")
DRAFT = Path("vllm/v1/worker/gpu/spec_decode/dspark/utils.py")
ROCM = Path("vllm/models/deepseek_v41/amd/rocm.py")
DSPARK = Path("vllm/models/deepseek_v41/amd/dspark.py")
FUSED_MARKOV = Path("vllm/models/deepseek_v41/amd/ops/fused_markov.py")
RDNA4_REL = Path("vllm/models/deepseek_v41/amd/rdna4")
EXTRA_AMD_FILES = (
    (ROCM, Path("amd/rocm.py")),
    (DSPARK, Path("amd/dspark.py")),
    (FUSED_MARKOV, Path("amd/ops/fused_markov.py")),
)

BASES = {
    "integration/v0.35.0": {
        MODEL: {
            # Stock vLLM v0.35.0
            "036c53d608ee99a4e72325d36fc72e71fbe6b54f6bd1002a5dec1ce604d98742",
        },
        DRAFT: {
            # Stock vLLM v0.35.0
            "8abcf4aa3240428881ee5210825df64fc851f21f6de139fd67cb00c0a6316198",
        },
    },
    "integration": {
        MODEL: {
            "b6b173415841ced1f3a27468287843d5b1a77a1950565bb4137148683ea383fc",
            "cf616a917ecd8696cb31966510998db7a052d834b8622fc3b7fe50eeeb3cd868",
            "c38e993e4641d004cb20be9ca1d1777537f0938b3d871937489e4c99131743a3",
            "4c49e4787352876e9073f29f14bf55753056a61059800e02d2713443fc16c56",
            "f4c8dd2bc9f644c3071ffe7eccb8201379490cdb7199dbd3813c4bec5d387ca0",
            # v0.5.1+gfx1201.paged (in-place upgrade)
            "1f8ca33395396f06a7f4b75c7ab547e26b6e0a92b78a430bb962d9253809525a",
            # v0.6.3+gfx1201.rdna4.fused (in-place upgrade)
            "9634f272bd89015bbc9533c4344ac31d03c1d68c2e096caa7e4d85222943ed4e",
            "11c0d50f37ac56e4e7ba8abf4f4f6c392be1dff1f627b6e8a43fba39f64b0986",
            # v0.6.0-v0.6.2+gfx1201.rdna4.fused (in-place upgrade)
            "8525c14e33d0121ee2c08e1bbec34610b19a587a7cc865ca74d1f0ceb78f3d8c",
            "7c041e68164b25f686e73fec42bb57bc014005709cf62078d1f372a0553feaa0",
            # v0.5.2+gfx1201.paged (in-place upgrade)
            "7af104a8286d4362b8f6124a7e42150ee4b869bf9deb828f249993427c549d53",
        },
        DRAFT: {
            "8abcf4aa3240428881ee5210825df64fc851f21f6de139fd67cb00c0a6316198",
            # v0.5.1+gfx1201.paged (in-place upgrade)
            "58052dc2bbe3c30ae2fe35341dfa1fce34d2c83f98abdcbaf4282f1bef68063b",
            # v0.6.3+gfx1201.rdna4.fused (in-place upgrade)
            "9634f272bd89015bbc9533c4344ac31d03c1d68c2e096caa7e4d85222943ed4e",
            "11c0d50f37ac56e4e7ba8abf4f4f6c392be1dff1f627b6e8a43fba39f64b0986",
            # v0.6.0-v0.6.2+gfx1201.rdna4.fused (in-place upgrade)
            "8525c14e33d0121ee2c08e1bbec34610b19a587a7cc865ca74d1f0ceb78f3d8c",
            "7c041e68164b25f686e73fec42bb57bc014005709cf62078d1f372a0553feaa0",
            # v0.5.2+gfx1201.paged (in-place upgrade)
            "47cd02e2ec5aaf89d367811a96df849759da75213457cb04f30ff37249211ce8",
        },
    },
    "integration/v0.34.0": {
        MODEL: {
            "d3570d307c6579ecc4246f071752fdb1d9bc6149cce3986cad4c70e2cea70be8",
            "066b7d60b6452b284bfdd88f9a5c20a16dea46719ced3cd12a7d6a3ab3380a7f",
            "3b1bb5c0c4c8d098eb701f46793c07c9d93d325dd0d3ae92f1dfca071514c27c",
            # v0.5.1+gfx1201.paged (in-place upgrade)
            "f660348d3f57de76afa44fa911426101e9c111568fd9e548dcf70971a74d7aeb",
            # v0.6.3+gfx1201.rdna4.fused (in-place upgrade)
            "9634f272bd89015bbc9533c4344ac31d03c1d68c2e096caa7e4d85222943ed4e",
            "11c0d50f37ac56e4e7ba8abf4f4f6c392be1dff1f627b6e8a43fba39f64b0986",
            # v0.6.0-v0.6.2+gfx1201.rdna4.fused (in-place upgrade)
            "8525c14e33d0121ee2c08e1bbec34610b19a587a7cc865ca74d1f0ceb78f3d8c",
            "7c041e68164b25f686e73fec42bb57bc014005709cf62078d1f372a0553feaa0",
            # v0.5.2+gfx1201.paged (in-place upgrade)
            "fa44d3c29ce52db3ca8aa6059ea408d4323e5b0f56f7d0bd07461bbede2b720f",
        },
        DRAFT: {
            "49c08ff8de103b7eb07906bcff31bebf88c5cf532fd938a20ab46943b1d929d4",
            # v0.5.1+gfx1201.paged (in-place upgrade)
            "5adeffd301cb39418141a8f821e5873a69d5faaf237260876c284e2bab7e5d34",
            # v0.6.3+gfx1201.rdna4.fused (in-place upgrade)
            "9634f272bd89015bbc9533c4344ac31d03c1d68c2e096caa7e4d85222943ed4e",
            "11c0d50f37ac56e4e7ba8abf4f4f6c392be1dff1f627b6e8a43fba39f64b0986",
            # v0.6.0-v0.6.2+gfx1201.rdna4.fused (in-place upgrade)
            "8525c14e33d0121ee2c08e1bbec34610b19a587a7cc865ca74d1f0ceb78f3d8c",
            "7c041e68164b25f686e73fec42bb57bc014005709cf62078d1f372a0553feaa0",
            # v0.5.2+gfx1201.paged (in-place upgrade)
            "1058b465b79b0590b8c7dc4d8322d5e81ebf5daf2ad26d64e06066bf9cc81a87",
        },
    },
}


def atomic_write(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".expert-cache-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _backup_file(dest: Path, current_bytes: bytes, parser) -> None:
    digest = hashlib.sha256(current_bytes).hexdigest()[:12]
    backup = dest.with_name(f"{dest.name}.before-expert-cache-{digest}")
    if backup.exists() and backup.read_bytes() != current_bytes:
        parser.error(f"Refusing to overwrite different backup {backup}")
    if not backup.exists():
        shutil.copy2(dest, backup)


def _rdna4_needs_sync(src_dir: Path, dst_dir: Path) -> bool:
    if not dst_dir.is_dir():
        return True
    for src in src_dir.rglob("*"):
        if src.is_dir() or "__pycache__" in src.parts or src.suffix == ".pyc":
            continue
        dst = dst_dir / src.relative_to(src_dir)
        if not dst.is_file() or dst.read_bytes() != src.read_bytes():
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--build-hip",
        action="store_true",
        help="After --apply, build _dsv41_rdna4_hip for gfx1201 via setup_rdna4.py.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass SHA-256 base-revision check (backups are still created).",
    )
    parser.add_argument(
        "--revision",
        choices=list(BASES.keys()),
        default="integration/v0.35.0",
        help="Integration tree to use when --force is set (default: integration/v0.35.0).",
    )
    args = parser.parse_args()
    root = args.vllm_root.resolve()
    package = Path(__file__).resolve().parent
    for path in (MODEL, DRAFT):
        if not (root / path).is_file():
            parser.error(f"Missing vLLM source {root / path}")
    current = {path: (root / path).read_bytes() for path in (MODEL, DRAFT)}

    matched_folder = None
    new = None
    for folder, hashes in BASES.items():
        cand = {path: (package / folder / path).read_bytes() for path in current}
        if all(
            current[p] == cand[p] or hashlib.sha256(current[p]).hexdigest() in hashes[p]
            for p in current
        ):
            matched_folder = folder
            new = cand
            break
    if matched_folder is None:
        if not args.force:
            parser.error(
                "AMD model and DSpark loader do not match a reviewed vLLM revision. "
                "Both files are required (or pass --force --revision integration/v0.35.0|integration|integration/v0.34.0)."
            )
        matched_folder = args.revision
        new = {path: (package / matched_folder / path).read_bytes() for path in current}

    # Install amd/{rocm.py,dspark.py,ops/fused_markov.py} + amd/rdna4/ on full vLLM trees
    install_rdna4 = (root / ROCM).is_file() and (package / "amd" / "rdna4").is_dir()
    extra_cur: dict[Path, bytes] = {}
    extra_new: dict[Path, bytes] = {}
    extra_changed: list[Path] = []
    if install_rdna4:
        for dst_rel, src_rel in EXTRA_AMD_FILES:
            rev_src = package / matched_folder / dst_rel
            chosen_src = rev_src if rev_src.is_file() else (package / src_rel)
            if (root / dst_rel).is_file() and chosen_src.is_file():
                extra_cur[dst_rel] = (root / dst_rel).read_bytes()
                extra_new[dst_rel] = chosen_src.read_bytes()
                if extra_cur[dst_rel] != extra_new[dst_rel]:
                    extra_changed.append(dst_rel)
    rdna4_changed = bool(install_rdna4 and _rdna4_needs_sync(package / "amd" / "rdna4", root / RDNA4_REL))

    changed = [p for p in current if current[p] != new[p]]
    for p in changed:
        compile(new[p], str(root / p), "exec")
    for p in extra_changed:
        compile(extra_new[p], str(root / p), "exec")

    if not changed and not extra_changed and not rdna4_changed:
        print("Both integrations are already installed.")
        if args.build_hip and args.apply and (root / RDNA4_REL / "csrc" / "setup_rdna4.py").is_file():
            _build_hip_ext(root / RDNA4_REL / "csrc")
        return

    if not args.apply:
        extras = [str(p.relative_to("vllm/models/deepseek_v41")) for p in extra_changed]
        if rdna4_changed:
            extras.append("amd/rdna4/")
        extra_msg = f" + {', '.join(extras)}" if extras else ""
        print(f"Compatible with {matched_folder}{extra_msg}. Use --apply to install both integrations.")
        return

    for p in changed:
        _backup_file(root / p, current[p], parser)
    for p in extra_changed:
        _backup_file(root / p, extra_cur[p], parser)

    written = []
    try:
        for p in changed:
            atomic_write(root / p, new[p])
            written.append(p)
        for p in extra_changed:
            atomic_write(root / p, extra_new[p])
            written.append(p)
        if rdna4_changed:
            shutil.copytree(
                package / "amd" / "rdna4",
                root / RDNA4_REL,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    except BaseException:
        for p in reversed(written):
            if p in extra_cur:
                atomic_write(root / p, extra_cur[p])
            elif p in current:
                atomic_write(root / p, current[p])
        raise

    print(
        f"Installed Full Fusion AMD model, DSpark loader"
        f"{', amd/rocm.py, amd/dspark.py, amd/ops/fused_markov.py, and amd/rdna4/' if install_rdna4 else ''} "
        f"from {matched_folder} in {root}"
    )
    if args.build_hip and (root / RDNA4_REL / "csrc" / "setup_rdna4.py").is_file():
        _build_hip_ext(root / RDNA4_REL / "csrc")


def _build_hip_ext(csrc_dir: Path) -> None:
    env = os.environ.copy()
    env.setdefault("PYTORCH_ROCM_ARCH", "gfx1201")
    print(f"Building _dsv41_rdna4_hip in {csrc_dir} (PYTORCH_ROCM_ARCH={env['PYTORCH_ROCM_ARCH']})...")
    subprocess.run(
        [sys.executable, "setup_rdna4.py", "build_ext", "--build-lib=.."],
        cwd=csrc_dir,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
