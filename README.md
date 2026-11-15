# emdata

Self-describing, HDF5-backed **particle sets** and **micrograph maps** for cryo-EM with converters to/from common formats.

## Core ideas

- **Grouped columns.** A particle set is a table whose columns are grouped by
  meaning (`image`, `source`, `position`, `shift`, `pose`, `ctf`, `optics`, ...).
  Only `id` is required; which groups are present determines what the set can do.
- **Declared conventions.** Every group states what its numbers mean (origin,
  anchor, shift sign, Euler convention, defocus sign, astigmatism axis, ...) as
  HDF5 attributes. Standard groups always use one canonical convention; converters
  translate at the boundary.
- **Lossless extensions.** Columns a converter cannot map go into `ext.<program>`
  groups, which every reader preserves.

## Development

```bash
uv sync                    # create .venv with runtime and dev dependencies
uv run pytest              # tests
uv run ruff check          # lint
uv run ruff format --check # formatting
uv run mypy                # type check
```
