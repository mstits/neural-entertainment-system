# Processes this run starts that outlive the shell that started them

Written before the launch, per the 2026-09-03 rule in MISTAKES.md: a
process meant to outlive its own tool call gets a row here first, and the
closeout reads this file and `ps` for anything still matching.

| started (UTC) | run dir | pid | pattern or purpose | expiry |
|---|---|---|---|---|
| 2026-09-09T02:44:56Z | /Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run3 | 39673 | `caffeinate -i /Users/stits/Documents/macos-emulation-and-training/.venv/bin/python /Users/stits/Documents/macos-emulation-and-training/scripts/forge_grant_driver.py --grant CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08 --out /Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run3 --stop-file /Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run3/STOP --max-blocks 20`, detached into its own session by scripts/detach.py, so the pid is also the process-group leader. It runs the signed grant blocks on wall cv_hall and nothing else. | Ends by itself when the grant ceiling refuses the next block, or when `/Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run3/STOP` appears. `bash scripts/forge_unattended_close.sh` writes that file and waits. No timer, no launchd job, and no restart after a reboot. |

Closeout pattern: `pgrep -fl forge_grant_driver`
Engine agent: booted out and disabled for this run; the close script puts
it back from `run_record.json`.
