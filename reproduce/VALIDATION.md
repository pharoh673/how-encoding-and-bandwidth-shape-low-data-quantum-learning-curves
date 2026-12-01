# Release checks

- The archived article and supplement match their recorded SHA-256 hashes.
  All 385 frozen workflow references match the research snapshot.
- The [preregistration index](../preregistration/records.json) covers all
  11 historical Git entries in the supplement and identifies 20
  byte-verified registered and historical blobs. The dates in that index
  are the original Git record.
- A Windows replay of this article and supplement consolidated 75,775
  archived grid runs and rebuilt both PDFs. The checks matched 556 article
  and 1,763 supplement number-bank references. All 73 cross-document links
  resolved in the archived and rebuilt PDFs. The archived PDFs render
  identically to their source PDFs after updating relative link targets.
- A Windows CPU smoke run matched all 24 archived test AUCs. An earlier
  validation replayed the same experiment archive on Ubuntu 24.04. The
  Windows regression suite in that validation reported 148 passing tests
  and one CUDA-only skip.
- The full dry run listed 75,775 unique grid keys across ten configurations.
  The complete fresh benchmark refit remains to be verified.

[Historical execution evidence](reference/execution/) · [Hardware comparison](ENVIRONMENT.md) · [Release manifest](../RELEASE_MANIFEST.json)

[Historical Git signature checks](../preregistration/signature-checks.json) record ten valid embedded SSH signatures and the unsigned environment-freeze commit.
