# Pruned on 2026-12-06

Lines of work from the week of 29 November to 6 December that were dropped: they pool over a row (against the decision
of 2026-12-06 that the length models take no average and no pooling of any kind), they gave bad results, or they sit
far from the thesis. The reasons in full are in `docs/NOTES_2026-12-06.md`, "Pruning the week". They ran from the
repository root; paths inside them assume their old places (`core/pynl/`, `jobs/pynl/`). Their partial run folders
are in `experiments/archive_pruned_2026-12-06/`, their logs in `log/`.

| file | was in | what | why dropped |
|---|---|---|---|
| `facet_emb_free.py`, `submit_facet_emb_free.sh` | `core/pynl/`, `jobs/pynl/` | the facet model without column averages, a learned vector per value | canceled before any result (job 12156255); weights per value cannot reach unseen values, and it pools over the row |
| `facet_digit_free.py`, `submit_facet_digit_free.sh` | `core/pynl/`, `jobs/pynl/` | facet digits v1: values as sequences of learned digit vectors, no `plus` | pools over the row; at epoch 10 of 60, rows of 3, Arithmetic exact was 13.3 / 5.1 / 3.8 (job 12156319, canceled); learning addition without `plus` is the opposite of the thesis's point that knowledge enters as a background relation |
| `submit_facet_axis_free_values.sh` | `jobs/pynl/` | the no-column-average facet model scored on values 0–100 and 0–1000 | canceled before it started (job 12156274); the model pools, and the value transfer of values as constants is already shown in RESULTS §15 |
