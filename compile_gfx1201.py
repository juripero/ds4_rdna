"""Compile cache kernels to gfx1201 code without requiring a live GPU."""

import json

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from vllm_expert_cache.backends.triton_mxfp4_kernels import (
    gather,
    gather_fused4,
    manage,
    manage_num_warps,
)


def main():
    target = GPUTarget("hip", "gfx1201", 32)
    results = []
    # R is a runtime int32 so one compiled binary covers all wave lengths 0..S.
    for policy, slots, id_type in (
        (0, 3, "*i32"),
        (0, 64, "*i32"),
        (1, 128, "*i32"),
        (0, 128, "*i64"),
        (0, 256, "*i32"),
    ):
        block = triton.next_power_of_2(slots)
        warps = manage_num_warps(block)
        signature = dict(
            zip(
                manage.arg_names[:9],
                [
                    id_type,
                    id_type,
                    "*i32",
                    "*i32",
                    "*i64",
                    "*i64",
                    "*i32",
                    "*i32",
                    "*i32",
                ],
            )
        )
        signature["R"] = "i32"
        source = ASTSource(
            manage,
            signature=signature,
            constexprs={
                "E": 256,
                "S": slots,
                "B": block,
                "POLICY": policy,
                "DECAY": 64,
            },
        )
        compiled = triton.compile(source, target=target, options={"num_warps": warps})
        results.append(
            {
                "kernel": "manage",
                "policy": policy,
                "slots": slots,
                "block": block,
                "num_warps": warps,
                "runtime_R": True,
                "id_type": id_type,
                "assembly": sorted(compiled.asm),
            }
        )

    for label, ptr_type, slab, block in (
        ("gather_i32_aligned", "*i32", 4096, 1024),
        ("gather_u8_tail", "*u8", 4099, 4096),
    ):
        source = ASTSource(
            gather,
            signature={
                "SRC": ptr_type,
                "DST": ptr_type,
                "MISS": "*i32",
                "N_MISS": "*i32",
                "MISS_SLOTS": "*i32",
            },
            constexprs={"SLAB": slab, "BLOCK": block},
        )
        compiled = triton.compile(source, target=target, options={"num_warps": 4})
        results.append(
            {
                "kernel": label,
                "ptr_type": ptr_type,
                "slab": slab,
                "block": block,
                "assembly": sorted(compiled.asm),
            }
        )

    for label, ptr_type, slabs, block in (
        ("gather_fused4_i32_aligned", "*i32", (16384, 8192, 512, 256), 1024),
        ("gather_fused4_u8_tail", "*u8", (4099, 2051, 131, 67), 4096),
    ):
        source = ASTSource(
            gather_fused4,
            signature={
                "SRC0": ptr_type,
                "DST0": ptr_type,
                "SRC1": ptr_type,
                "DST1": ptr_type,
                "SRC2": ptr_type,
                "DST2": ptr_type,
                "SRC3": ptr_type,
                "DST3": ptr_type,
                "MISS": "*i32",
                "N_MISS": "*i32",
                "MISS_SLOTS": "*i32",
            },
            constexprs={
                "SLAB0": slabs[0],
                "SLAB1": slabs[1],
                "SLAB2": slabs[2],
                "SLAB3": slabs[3],
                "BLOCK": block,
            },
        )
        compiled = triton.compile(source, target=target, options={"num_warps": 4})
        results.append(
            {
                "kernel": label,
                "ptr_type": ptr_type,
                "slabs": list(slabs),
                "block": block,
                "assembly": sorted(compiled.asm),
            }
        )

    print(
        json.dumps(
            {
                "target": "gfx1201",
                "triton_version": triton.__version__,
                "compiled": results,
                "executed_on_gpu": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
