# How encoding and bandwidth shape low-data quantum learning curves

This numerical reproduction release contains the benchmark data and splits, run records, code, configurations and results. Its replay consolidates 75,775 archived fits across ten configurations and regenerates the analysis tables and number bank. [Reproduction guide](reproduce/README.md) · [Preregistration records](preregistration/README.md) · [File manifest](RELEASE_MANIFEST.json)

## Replay the archived runs

Use Python 3.12 in an isolated environment. Run these commands from the archive root.

```console
python -m pip install -r requirements-replay.txt
python reproduce/run.py quick
```

The [reproduction guide](reproduce/README.md) also covers a reduced smoke test and resumable full refit. The [release contents](RELEASE.md) locate the benchmark inputs and archived evidence.

## Contact

Farhad Amanolahi maintains the repository and handles code and reproduction questions at [farhadamaniphysics@gmail.com](mailto:farhadamaniphysics@gmail.com).
