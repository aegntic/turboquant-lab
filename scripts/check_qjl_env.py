import importlib
import os
import platform
import sys


MODULES = [
    "torch",
    "transformers",
    "datasets",
    "tqdm",
    "fastchat",
    "numpy",
    "scipy",
    "jieba",
    "rouge",
]


def check_module(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - diagnostic script
        return f"missing ({exc!r})"
    version = getattr(module, "__version__", "unknown")
    return f"ok (version={version})"


def main() -> int:
    print("python_executable:", sys.executable)
    print("python_version:", sys.version.replace("\n", " "))
    print("platform:", platform.platform())
    print("cwd:", os.getcwd())
    for module_name in MODULES:
        print(f"{module_name}:", check_module(module_name))
    try:
        import torch

        print("torch_cuda_available:", torch.cuda.is_available())
        print("torch_cuda_version:", torch.version.cuda)
        print("torch_device_count:", torch.cuda.device_count())
        if torch.cuda.is_available():
            print("torch_device_name:", torch.cuda.get_device_name(0))
    except Exception as exc:  # pragma: no cover - diagnostic script
        print("torch_runtime_check:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
