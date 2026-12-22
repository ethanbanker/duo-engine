# Desktop results for Glimmer 1.5 30B (7800 XT + 1080 Ti)

Each file is the report a test wrote on the desktop, copied as it came. Times are Pacific. The plan and what each result means are in [ideas/GLIMMER-PLAN.md](../ideas/GLIMMER-PLAN.md).

| file | test | when | what it showed |
|---|---|---|---|
| glimmer-baseline-results-2026-12-21.md | `glimmer-baseline` | Dec 21, 3:05 PM | the starting point for the five-hypothesis table |
| check-cost-results-2026-12-21-first.md | `check-cost` | Dec 21, 4:48 PM | what a check costs per card at 1-16 positions; patch 0014 for 9-16 positions |
| check-time-results-2026-12-21.md | `check-time` | Dec 21, 5:18 PM | where one check's time goes: big model, drafter calls, gaps |
| check-fix-results-2026-12-21.md | `check-fix` | Dec 21, 6:45 PM | 1080 Ti block shapes (patch 0017): one small win, no Glimmer gain |
| check-cost-results-2026-12-21-patch0018.md | `check-cost` | Dec 21, 10:29 PM | patch 0018's shared-activation kernel: slower everywhere |
| tree-probe-results-2026-12-21.md | `tree-probe` | Dec 21, 11:36 PM | what trees of drafter guesses would keep: up to 4.3, ceiling 5.3 |
| check-cm-results-2026-12-22.md | `check-cm` | Dec 22, 10:19 AM | patch 0020 matrix-core check: flat in positions but 3.5x too slow |
| draft-info-results-2026-12-22.md | `draft-info` | Dec 22, 10:19 AM | the drafter file: q4_0, 5 layers, shared head, no reduced vocab |
| draft-tune-results-2026-12-22.md | `draft-tune` | Dec 22, 10:30 AM | smaller vocab, placement, CUDA graphs: no win |
| layer-share-results-2026-12-22.md | `layer-share` | Dec 22, 10:53 AM | 77% of layers fills the Radeon: no room past 73% |
| moe-time-results-2026-12-21-1520.md | `moe-time` | Dec 21, 3:20 PM | from the 35B-A3B work, kept for reference |

Where it stands: start-glimmer.sh (73% of layers on the Radeon, drafting 4) at about 48 tok/s thinking and 2.89 kept per check. Nothing above beat it.
