"""Download the LoFTR outdoor checkpoint into the torch hub cache.

The reconstruction code refuses to fetch weights by itself. Run this script once
before Mode C (pretrained LoFTR).
"""
from __future__ import annotations

from pathlib import Path

import torch
from kornia.core.download import load_state_dict_from_url
from kornia.feature.loftr.loftr import urls


def main() -> None:
    destination = Path(torch.hub.get_dir()) / "checkpoints" / "loftr_outdoor.ckpt"
    if destination.exists():
        print(f"Already cached: {destination}")
        return
    load_state_dict_from_url(urls["outdoor"], map_location="cpu", weights_only=True)
    print(f"Saved {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
