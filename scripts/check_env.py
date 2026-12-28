"""Проверка окружения Diffusion-LM: версии, CUDA, bf16, смоук-тест matmul."""
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")

    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA доступна: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / 1024**3
        print(f"GPU: {props.name} ({vram_gb:.1f} GiB, sm_{props.major}{props.minor})")
        print(f"CUDA runtime: {torch.version.cuda}, cuDNN: {torch.backends.cudnn.version()}")

        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"bfloat16: {'OK' if bf16_ok else 'НЕ ПОДДЕРЖИВАЕТСЯ'}")

        # смоук-тест: matmul в bf16 на GPU
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        c = a @ b
        torch.cuda.synchronize()
        assert c.shape == (1024, 1024) and torch.isfinite(c.float()).all()
        print("Смоук-тест bf16 matmul на GPU: OK")
    else:
        print("ВНИМАНИЕ: CUDA недоступна — обучение будет только на CPU.")
        print("Проверьте: nvidia-smi, драйвер, и что torch установлен с CUDA-индексом.")

    import numpy, einops, tokenizers, datasets, yaml  # noqa: F401
    print(f"numpy {numpy.__version__}, einops {einops.__version__}, "
          f"tokenizers {tokenizers.__version__}, datasets {datasets.__version__}")

    import pytest  # noqa: F401
    print("Все зависимости импортируются: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
