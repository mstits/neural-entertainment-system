"""Record a BC demo tape, optionally warm-started at a save-state.

Opens the keyboard-driven PlayWindow so a human can record a focused
demonstration. With --state, the emulator boots straight into that
save-state (e.g. drop into 1-4 and record only that level instead of a
full 1-1->1-4 run). The recorded `.state.bin` tape pairs with the SAME
--state when fed to scripts/bc_pretrain.py --start-state.

NOTE: this is an OPTIONAL human-in-the-loop path. The project's primary
goal is fully autonomous learning (no demos); keep this for cases where
a level resists every autonomous lever.

Usage:
  python scripts/record_demo.py --rom "roms/Super Mario Bros. (World).nes" \
      --state checkpoints/super_mario_bros/smb_curriculum/stage_1_4.state
  # play (arrows=D-pad, Z=A/jump, X=B/run), click "Save BC Tape", note the path
  # then:
  python scripts/bc_pretrain.py --profile configs/smb_1_4.yaml \
      --rom "roms/Super Mario Bros. (World).nes" --demo <tape>.state.bin \
      --start-state checkpoints/super_mario_bros/smb_curriculum/stage_1_4.state \
      --out checkpoints/mario_1_4_bc/vanilla_ppo_iter_00000.pt

Recording a tape a receipt can cite (--frame-skip):

  --frame-skip N holds each keypress for N emulator frames and, on Save
  BC Tape, writes two more files beside the BC tape: a one-byte-per-action
  tape and a sidecar JSON. That is the form the Level 1 door root uses
  (docs/receipts/zelda_l1/door/zelda_l1_entrance.sidecar.json) and the
  form the frame witness replays in its --tape mode. Press M while
  playing to record the frame index of a moment worth pointing at; the
  indices land in the sidecar's `marks`. --player names who played.

  python scripts/record_demo.py \
      --rom "roms/Legend of Zelda, The (USA) (Rev A).nes" \
      --state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
      --frame-skip 4 --player "Matthew Stits"

  A tape recorded this way is declared knowledge: it calibrates an
  instrument, it is never the tape a claim cites. The sidecar says so.

  Without --frame-skip the window records exactly as it always has: one
  keypress per frame, BC tape only, no sidecar.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    """The parser, built apart from main() so its defaults can be read
    without importing PyQt6."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--state", default=None,
                    help="save-state to warm-start the recording from "
                         "(omit to record from power-on)")
    ap.add_argument("--frame-skip", type=int, default=1,
                    help="emulator frames each keypress is held for "
                         "(default 1: one keypress per frame, BC tape "
                         "only). Above 1, Save BC Tape also writes a "
                         "one-byte-per-action tape and a sidecar JSON")
    ap.add_argument("--player", default=None,
                    help="who is playing; recorded in the sidecar")
    return ap


def main() -> int:
    args = build_parser().parse_args()

    if args.state and not Path(args.state).exists():
        print(f"start-state not found: {args.state}", file=sys.stderr)
        return 2
    if args.frame_skip < 1:
        print(f"--frame-skip must be at least 1: {args.frame_skip}",
              file=sys.stderr)
        return 2

    from PyQt6.QtWidgets import QApplication
    from src.gui.play_window import PlayWindow

    app = QApplication(sys.argv)
    win = PlayWindow(rom_path=args.rom, start_state_path=args.state,
                     frame_skip=args.frame_skip, player=args.player)
    win.show()
    where = f"warm-started at {Path(args.state).name}" if args.state else "from power-on"
    print(f"[record_demo] PlayWindow open ({where}). "
          f"Controls: arrows=D-pad, Z=A(jump), X=B(run). "
          f"Click 'Save BC Tape' when done.")
    if args.frame_skip > 1:
        print(f"[record_demo] frame_skip={args.frame_skip}: each keypress is "
              f"held for {args.frame_skip} frames. M marks a frame. Save BC "
              f"Tape writes <stem>.tape.bin and <stem>.sidecar.json beside "
              f"the BC tape.")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
