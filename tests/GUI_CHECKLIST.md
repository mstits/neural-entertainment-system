# Manual GUI Test Checklist

Run `make selftest` for the automated offscreen widget check. Exercise
the desktop interactions below in a real macOS session. If Qt fails
under captured output, use the dedicated self-test entry point.
See [the runbook](../docs/README.md#interfaces-and-diagnostics).
The Zelda pixel comparison is a headless CLI experiment.

## Launch
- [ ] `make gui` starts with no tracebacks on stderr
- [ ] Main window titled "NES" appears at roughly 720×540
- [ ] Game profile dropdown is populated from `configs/*.yaml`

## ROM picker
- [ ] Clicking "Choose ROM…" opens a file dialog filtered to `*.nes`
- [ ] Selecting a ROM updates the label next to "ROM:"

## Start/Stop
- [ ] Clicking Start with no ROM shows the "Choose a ROM first." message
- [ ] Clicking Start with a valid ROM:
    - opens the emulator grid window
    - opens the metrics window
    - start button disables, stop enables
- [ ] Metrics label updates ≤1s after start (shows "Generation: 0…")
- [ ] Emulator grid updates at roughly 30 fps
- [ ] Clicking Stop closes the grid + metrics windows and re-enables Start

## Shutdown
- [ ] Closing the main window cleanly exits the process
- [ ] No stray `.venv/bin/python` processes remain (`pgrep -f src.gui.main`)
- [ ] No stray emulator/trainer threads hold the ROM open after quit
      (`lsof roms/<game>.nes` empty once the process is gone)

  (The old step here checked for `/tmp/psm_*` shared-memory leaks.
  Removed 2026-12-17: that machinery no longer exists -- the GUI uses
  plain in-process queues, no multiprocessing, no shm -- so the check
  could never fail and only implied state that isn't there.)

## Standalone headless self-check
- [ ] `QT_QPA_PLATFORM=offscreen python tests/gui_selftest.py` prints
      "GUI selftest OK"

## Play window -- modal dialogs vs the emulator timer (M1, 2026-12-17)
- [ ] While recording, press S and let the save dialog sit open 5s:
      the status frame counter must NOT advance and the saved state
      must be from keypress time, not dialog-close time
- [ ] Same for "Save BC Tape": frame count frozen while the dialog is
      open; cancelling the dialog resumes recording at the pre-dialog
      count
- [ ] Closing the window with unsaved frames: the emulator stays
      frozen behind the prompt, Cancel keeps playing, Save snapshots
      keypress state

## Tape provenance sidecars (H2, 2026-12-17)
- [ ] After any Save State / Save BC Tape, a `<name>.state.bin.provenance.json`
      sidecar appears next to the file naming the backend, ROM digest,
      and warm-start path
- [ ] Saving a start state on nes_core reports "(N bytes (state))",
      not a bogus frame count (L1)

## Replay window -- genome arch mismatch (H4, 2026-12-17)
- [ ] Loading a checkpoint whose genome #N has a different action
      count than the profile: the tile FREEZES (no ghost play from the
      previous genome's weights), status names the mismatch, and
      picking a compatible genome resumes playback

## Malformed metrics rows (M2, 2026-12-17)
- [ ] Hand-editing a non-numeric value into metrics.jsonl mid-run
      produces one warning in the log and both windows keep updating
      (no app exit)
