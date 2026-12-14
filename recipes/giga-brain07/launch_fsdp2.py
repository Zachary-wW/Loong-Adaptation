"""Launch the bound GigaBrain collector on an FSDP2 CUDA allocation."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check_cuda_build() -> None:
    import torch
    import triton
    import triton.language as tl
    from triton.backends.nvidia.driver import CudaUtils

    CudaUtils()
    print("CUDA_BUILD_CHECK_OK: Triton CUDA helper compiled and loaded", flush=True)

    @triton.jit
    def add_one(source, dest, width: tl.constexpr):
        offset = tl.arange(0, width)
        tl.store(dest + offset, tl.load(source + offset) + 1)

    device = torch.device("cuda:0")
    source = torch.arange(16, device=device, dtype=torch.int32)
    dest = torch.empty_like(source)
    add_one[(1,)](source, dest, 16)
    torch.cuda.synchronize(device)
    result = dest.tolist()
    if result != list(range(1, 17)):
        raise RuntimeError(f"Triton CUDA probe returned unexpected values: {result}")
    print(f"CUDA_KERNEL_CHECK_OK: Triton kernel on {device} returned {result}", flush=True)


def main(args: list[str]) -> int:
    if args == ["--check-cuda-build"]:
        check_cuda_build()
        return 0

    with tempfile.TemporaryDirectory(prefix="cuda-build-") as cache:
        result = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--check-cuda-build"],
            env={**os.environ, "TRITON_CACHE_DIR": cache},
        )
    if result.returncode:
        print("CUDA_BUILD_CHECK_FAILED: Triton CUDA helper or kernel check failed; see stderr above", file=sys.stderr)
        return 2
    allocation = os.environ.get("MODELADAPTER_GPU_IDS") or os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    )
    # A direct launcher invocation is a single-device smoke run. Formal Task
    # launches always bind an explicit allocation through the environment.
    if not allocation:
        allocation = "0"
    gpu_ids = [item.strip() for item in allocation.split(",") if item.strip()]
    if not gpu_ids or any(not item.isdigit() for item in gpu_ids):
        raise SystemExit("GPU allocation must be an explicit comma-separated integer list")
    gpu_ids = [str(int(item)) for item in gpu_ids]
    if len(gpu_ids) != len(set(gpu_ids)):
        raise SystemExit("GPU allocation contains duplicate devices")
    os.execv(sys.executable, [
        sys.executable, "-B", "-u", "-m", "accelerate.commands.launch",
        "--use_fsdp", "--fsdp_version", "2",
        "--num_processes", str(len(gpu_ids)), "--num_machines", "1",
        "--gpu_ids", ",".join(gpu_ids),
        "--main_process_ip", "127.0.0.1", "--main_process_port", "0",
        "--num_cpu_threads_per_process", "2", "--mixed_precision", "no",
        "--fsdp_auto_wrap_policy", "TRANSFORMER_BASED_WRAP",
        "--fsdp_transformer_layer_cls_to_wrap", "SiglipEncoderLayer,Gemma2DecoderLayerWithExpert",
        "--fsdp_cpu_ram_efficient_loading", "false",
        "--fsdp_state_dict_type", "FULL_STATE_DICT",
        *args,
    ])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
