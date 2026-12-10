#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build standalone vllm_ascend/_flash_attn_out_abi28.so against CANN 9.2.0 28-arg ABI."""

import glob
import os
import pathlib
import subprocess

import torch_npu
from torch.utils.cpp_extension import include_paths, library_paths


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_cpp = str(repo_root / "tools" / "flash_attn_out" / "flash_attn_out_abi28.cpp")
    npu_dir = os.path.dirname(torch_npu.__file__)
    ascend_home = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest")
    so_out = str(repo_root / "vllm_ascend" / "_flash_attn_out_abi28.so")
    adapter_srcs = sorted(glob.glob(str(repo_root / "csrc" / "aclnn_torch_adapter" / "*.cpp")))

    cmd = [
        "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        src_cpp,
        *adapter_srcs,
        f"-I{repo_root / 'csrc'}",
        f"-I{npu_dir}/include",
        f"-I{ascend_home}/include",
        *[f"-I{p}" for p in include_paths()],
        f"-L{npu_dir}/lib",
        f"-L{ascend_home}/lib64",
        *[f"-L{p}" for p in library_paths()],
        "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu", "-lascendcl",
        "-o", so_out,
    ]
    subprocess.check_call(cmd)
    print(f"Built {so_out}")


if __name__ == "__main__":
    main()
