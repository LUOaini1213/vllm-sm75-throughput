# Edits to the raw evidence (2026-11-03 and 2026-12-24)

The run logs and manifests in this folder are kept as they were written, with two
exceptions. Three files contained the absolute path of the author's local checkout
(a WSL `/mnt/c/Users/...` path). On 2026-11-03 that prefix was replaced with
`<repo>/streaming_accounting_20260918`, the present path of the folder above this one:

| File | Occurrences replaced |
|---|---:|
| `local_20260918T054332Z/fp16_server.log` | 1 line (traceback `File "..."`) |
| `local_20260918T054332Z/manifest.json` | 1 (`experiments[0].command[1]`) |
| `local_20260918T054433Z/manifest.json` | 2 (`experiments[*].command[1]`) |

No measured value, timestamp, token count or status changed. Because
`local_20260918T054433Z/manifest.json` changed, its sha256 in `summary.json`
changed too; `summary.json` and `../RESULTS.md` were regenerated with
`python analyze_results.py`, and `python analyze_results.py --check` (run in CI)
confirms both still follow from the raw files. On 2026-12-24 one word in the text
printed on line 71 of `historical_check_claims.log` was brought in line with what
`check_claims.py` prints today.
