# Validation and provenance

- [Frozen payload manifest](payloads.sha256) identifies the derived inputs, results, figures and historical verification receipts.
- [Frozen source manifest](source.sha256) identifies the implementation, configuration and source map.
- [Historical Debian validation](Submission_Linux_Check.txt) records 52 checks against the archived evidence. That run used Python 3.11.2, Debian 12.15 x86-64, the original KIT processed archive and pinned Linux wheels.
- [Historical workflow receipts](Linux_Receipts/) document the earlier benchmark runs and expected differences across numerical environments. The path map allows the older receipts to be read against the reorganised folders.

Use the [reproduction guide](../../Documentation/Reproducibility.md) to check the archived results and run the workflows.
