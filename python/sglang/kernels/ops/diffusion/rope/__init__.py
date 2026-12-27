"""Rotary embeddings and the QK-norm chains fused around them."""

import torch


def supports_minimax_h3_hcu_qk(device: int | torch.device) -> bool:
    """Use the same HIP targets for the DiT, text refiner and four-head kernel."""
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").partition(":")[0]
    return arch in ("gfx936", "gfx946")
