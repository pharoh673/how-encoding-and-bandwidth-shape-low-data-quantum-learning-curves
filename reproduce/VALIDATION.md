# Numerical release checks

- Saved-results replay consolidated 75,775 fits across ten configurations. The complete run table and all 43 regenerated numerical tables matched the frozen replay exactly.
- The numeric checker verified the 984 reference values and their intervals listed in `reference/checked_number_ids.txt`. The full dry run enumerated 75,775 planned grid keys.
- Earlier Windows CPU smoke validation matched 24 archived test AUCs. The archived regression suite reported 148 passes and one CUDA-only skip. The complete fresh benchmark refit remains unverified.

[Preregistration index](../preregistration/records.json) · [Historical execution evidence](reference/execution/) · [Hardware and dependencies](ENVIRONMENT.md) · [Release manifest](../RELEASE_MANIFEST.json)
