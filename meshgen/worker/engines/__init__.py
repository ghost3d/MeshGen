"""Engine adapter registry for MeshGen worker."""

from __future__ import annotations

from .base import BaseEngineAdapter
from .hunyuan3d import Hunyuan3DAdapter
from .trellis2 import Trellis2Adapter
from .triposg import TripoSGAdapter
from .triposr import TripoSRAdapter
from .ultrashape import UltraShapeAdapter

_ADAPTERS: dict[str, type[BaseEngineAdapter]] = {
    "hunyuan3d": Hunyuan3DAdapter,
    "trellis2": Trellis2Adapter,
    "triposg": TripoSGAdapter,
    "triposr": TripoSRAdapter,
    "ultrashape": UltraShapeAdapter,
}


def get_adapter(engine_family: str) -> BaseEngineAdapter:
    cls = _ADAPTERS.get(engine_family)
    if cls is None:
        raise ValueError(f"Unsupported engine family '{engine_family}'. Available: {', '.join(_ADAPTERS)}")
    return cls()
