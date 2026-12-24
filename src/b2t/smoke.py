"""Check the machine: GPU, memory, data. Same arguments as b2t.train, needs no code from you."""

import os
import shutil
import sys

import torch

from b2t.paths import data_dir, session_files


def main() -> None:
    print("python", sys.version.split()[0], "| torch", torch.__version__, "| cpus", os.cpu_count())
    print("free disk (GB)", shutil.disk_usage(".").free // 10**9)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            g = torch.cuda.get_device_properties(i)
            print(f"gpu {i}: {g.name}, {g.total_memory / 2**30:.1f} GiB")
        x = torch.randn(1000, 1000, device="cuda")
        print("gpu matmul ok:", torch.isfinite(x @ x).all().item())
    else:
        print("no CUDA | mps:", torch.backends.mps.is_available())
    try:
        print("data:", data_dir())
        print({s: len(session_files(s)) for s in ("train", "val", "test")}, "session files")
    except FileNotFoundError as e:
        print("data: not found.", e)


if __name__ == "__main__":
    main()
