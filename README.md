# emdata

Self-describing, HDF5-backed **particle sets** and **micrograph maps** for cryo-EM with converters to/from common formats.

## Core ideas

- **Grouped columns.** A particle set is a table whose columns are grouped by
  meaning (`image`, `source`, `position`, `shift`, `pose`, `ctf`, `optics`, ...).
  Only `id` is required; which groups are present determines what the set can do.
- **One self-described format.** What the numbers mean (origin, shift sign, Euler convention, defocus sign, astigmatism axis, ...) is fixed by the specification and summarized in every file's `conventions` attribute Converters for common data format read into / wrote from this format. Metadata that varies with the data, such as the state of particle images or what a score means, is stored as group attributes.
- **Lossless extensions.** Columns a converter cannot map go into `ext.<program>`
  groups, which every reader preserves.

## Development

```bash
uv sync                    # create .venv with runtime and dev dependencies
uv run pytest              # tests
uv run --group reference pytest  # also against torch-ctf, roma, torch-fourier-slice
uv run ruff check          # lint
uv run ruff format --check # formatting
uv run mypy                # type check
```
