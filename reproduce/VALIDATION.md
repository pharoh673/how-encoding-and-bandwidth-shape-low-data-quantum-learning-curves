# Release checks

- The archived article and supplement match their recorded SHA-256 hashes.
  All 385 frozen workflow references match the research snapshot.
- The [preregistration index](../preregistration/records.json) covers all
  11 historical Git entries in the supplement and identifies 20
  byte-verified registered and historical blobs. The dates in that index
  are the original Git record.
- Windows and Ubuntu replay each consolidated 75,775 archived grid runs,
  built both PDFs and resolved all 73 cross-document links. The number
  checks matched 560 article and 1,763 supplement bank references on both
  platforms.
- A separate Windows CPU smoke run matched all 24 archived test AUCs. The
  Windows regression suite reported 148 passing tests and skipped the
  CUDA-only test in the CPU environment.
- The full dry run listed 75,775 unique grid keys across ten configurations.
  The complete fresh benchmark refit remains to be verified.

[Historical execution evidence](reference/execution/) · [Hardware comparison](ENVIRONMENT.md) · [Release manifest](../RELEASE_MANIFEST.json)

[Historical Git signature checks](../preregistration/signature-checks.json) record ten valid embedded SSH signatures and the unsigned environment-freeze commit.
