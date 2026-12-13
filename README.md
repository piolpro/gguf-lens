# gguf-lens

Inspect GGUF model files without dependencies: metadata, tensor inventory, shapes and approximate memory footprint.

![CI](https://github.com/piolpro/gguf-lens/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`gguf-lens` reads the GGUF binary container directly. It is useful before downloading, serving or quantizing a model because it exposes architecture metadata, tensor layout and approximate weight memory without importing machine-learning frameworks.

## Features

- Parses GGUF metadata key/value types
- Lists tensor names, dimensions, type and byte offsets
- Estimates model weight bytes from tensor type bit widths
- JSON and human-readable output
- Python 3.9+ standard library only

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
gguf-lens inspect model.Q4_K_M.gguf
gguf-lens inspect model.Q4_K_M.gguf --json > model-report.json
```

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).
