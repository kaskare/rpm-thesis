# Unused tools (moved here 2026-11-29)

No job, script or result in `docs/RESULTS.md` uses these. They are kept in case they are wanted again; they ran from
the repository root, so paths inside them assume their old places.

| file | was in | what |
|---|---|---|
| `extract_objects.py` | `core/frontend/` | the ResNet-18 frontend's object extraction, run by hand on RAVEN images; the pixel pipeline (`core/pynl/pixel_pipeline.py`) loads the frontend itself |
| `sample_constellations.py` | `scripts/` | samples RAVEN / I-RAVEN files per constellation and saves preview images |
| `visualize_iraven_npz.py` | `scripts/` | draws the panels of an I-RAVEN `.npz` file |
