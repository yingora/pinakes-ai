# Release validation

This repository starts from an independently initialized source export. Its CI runs the regression suite on Ubuntu and Windows, Python 3.11 and 3.12. Results for the exact release tip are available in [GitHub Actions](https://github.com/yingora/pinakes-ai/actions/workflows/ci.yml).

Native PowerShell cases run on Windows and are skipped on Unix. Regression success verifies engineering behavior; it does not establish semantic correctness for arbitrary research questions. Source-line tests include 300 mixed Markdown configurations.

Independent clone, installation and fictional-demo results will be recorded after execution. Model weights, private research history and raw historical evaluation logs are not part of this repository. Historical aggregate metrics are documented separately in RESEARCH-RESULTS.md and must not be attributed to the current runtime.
