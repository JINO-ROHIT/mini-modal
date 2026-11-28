import minimodal


@minimodal.function(gpu="MI300X")
def matmul(values=None, *, scale=1):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Expected a ROCm build of PyTorch with an accessible AMD GPU")
    print(torch.cuda.get_device_name(0))
    if values is None:
        values = [[1., 2.], [3., 4.]]
    matrix = torch.tensor(values, device="cuda")
    return ((matrix @ matrix) * scale).cpu().tolist()


@minimodal.function()
def fail():
    raise ValueError("failure fix up")


if __name__ == "__main__":
    print(matmul.remote([[1., 2.], [3., 4.]], scale=2))
