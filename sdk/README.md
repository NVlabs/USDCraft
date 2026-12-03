# USDCraft SDK

`sdk` is the Python library an asset's `model.py` is written with: parts, geometry, materials,
joints, soft bodies, cables, liquids and interactions, plus the URDF and USD exporters. The agent
reads its documentation while it writes an asset; you can use it the same way.

```python
from sdk import *   # see _docs/common/00_quickstart.md for a complete model
```

## Documentation

Start with [`_docs/common/00_quickstart.md`](_docs/common/00_quickstart.md), then open what the
asset needs:

| Document | Covers |
| --- | --- |
| [`20_core_types.md`](_docs/common/20_core_types.md) | Units, geometry, materials, physics types and body models |
| [`21_dynamic_rods.md`](_docs/common/21_dynamic_rods.md) | Cables, cords, chains and springs |
| [`22_dynamic_surfaces.md`](_docs/common/22_dynamic_surfaces.md) | Cloth and other thin soft parts |
| [`23_dynamic_volumes.md`](_docs/common/23_dynamic_volumes.md) | Soft solids, inflated and filled bodies |
| [`24_deformable_attachments.md`](_docs/common/24_deformable_attachments.md) | Joining soft parts to rigid parts and to each other |
| [`30_articulated_object.md`](_docs/common/30_articulated_object.md) | Parts, joints, frames, interactions and liquids |
| [`40_assets.md`](_docs/common/40_assets.md) | Mesh files and other dependencies |
| [`50_placement.md`](_docs/common/50_placement.md) | Placing parts on surfaces |
| [`70_probe_tooling.md`](_docs/common/70_probe_tooling.md) | Probes for measuring a model while writing it |
| [`80_testing.md`](_docs/common/80_testing.md) | `run_tests()` and assertions |
| [`_docs/base/`](_docs/base/) | Built-in procedural geometry |
| [`_docs/cadquery/`](_docs/cadquery/) | CadQuery modeling |

[`_examples/`](_examples/) holds complete example models. [`_profiles.py`](_profiles.py) lists the
documents and examples the agent is given.

## Layout

- [`_core/`](_core/): the library and its exporters.
- [`_extensions/cadquery/`](_extensions/cadquery/): the CadQuery extension and gear generator.
- [`_docs/`](_docs/), [`_examples/`](_examples/): documentation and examples.
