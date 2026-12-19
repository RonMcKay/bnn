import torch


def _as_tensor(value) -> torch.Tensor:
    # Tensors are used as given, like `nn.Parameter` does. Numbers become a new
    # tensor for every call, so distributions never share their parameters.
    if isinstance(value, torch.Tensor):
        return value
    return torch.tensor(value, dtype=torch.get_default_dtype())


def _format_tensor(value: torch.Tensor) -> str:
    if value.numel() == 1:
        return str(round(value.item(), 5))
    return f"tensor(shape={tuple(value.shape)})"
