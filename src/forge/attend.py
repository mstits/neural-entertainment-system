"""The human-facing door onto the attended log: one review sitting, its
minutes, and the blocks it covered.

    python -m src.forge.attend --author matthew --minutes 10 \
        --covers c1-pilot_0 c1-pilot_1 --source declared

WHY THIS FILE EXISTS. ``src/forge/block.py::append_attended`` writes a
declaration and validates its shape. It cannot validate its truth, and
it cannot tell who called it: ``author`` is a string, and a script
passing ``author="ci-bot"`` produces a row indistinguishable from one a
person typed. That is not a bug in the validation, it is the limit of
what a library function can see. Reviewed by a skeptic on 2026-09-07,
the shipped Clause E code had no boundary of any kind between the two,
so this module is the boundary.

WHAT THE BOUNDARY ACTUALLY IS. This entry point refuses to write when
stdin is not a terminal, unless the caller passes
``--i-am-a-human-reviewing``. That is the whole mechanism, and it is
worth saying plainly what it is and is not:

  * It is not authentication. It proves nothing about who is at the
    keyboard, and a script determined to write a declaration can pass
    the flag as easily as a person can.
  * It is a place to put the claim. A declaration is a HUMAN'S CLAIM
    about minutes a human spent. The code can check the claim's shape,
    scope it to one grant, and refuse an id nothing ran; it cannot
    check the claim. The flag makes an automated writer state, in the
    command line that appears in a shell history and a process list,
    that a person is standing behind these minutes.
  * It is a tripwire, not a wall. An interactive session passes without
    the flag because a person is there. A cron job, a CI step or a
    driver script does not, so a declaration cannot appear in the log
    as a side effect of some other automation without somebody having
    written the flag into that automation on purpose.

The grant's leverage ratio has a human number in its denominator. This
module cannot make that number honest. It can make the moment it is
entered a deliberate one, and it can make an automated writer leave a
mark. Everything past that is the reviewer's word, which is what the
ruling of 2026-09-04 09:30 asked for.

THE OTHER DOOR, FOR AN HONEST MACHINE (BL-5, Matthew's ruling of
2026-09-08 09:30: "a machine-written attendance declaration does not
count as review"). ``--writer machine`` writes without
``--i-am-a-human-reviewing`` and without a terminal on stdin -- it does
not need the tripwire above, because it does not claim to be a human in
the first place. The row it writes carries ``"writer": "machine"``, and
``resolve_attended_hours`` reads a block covered only by such a row as
unreviewed. This is the honest version of the gap the tripwire above
was built for: before this existed, an automated caller either passed
``--i-am-a-human-reviewing`` (a false claim) or was refused outright
with no way to leave a true one.

Exit codes: 0 wrote the declaration, 2 bad usage (argparse), 3 refused
because stdin is not a terminal and neither the human flag nor
``--writer machine`` was given, 4 refused by ``append_attended``
(unknown block id, covers list spanning two grants, a superseded row
shape).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.forge.block import (
    ATTENDED_SOURCES,
    ATTENDED_WRITERS,
    AttendedSourceError,
    DEFAULT_ATTENDED_LOG,
    DEFAULT_BLOCK_INDEX,
    append_attended,
    read_block_leverage,
)

#: stdin is not a terminal and ``--i-am-a-human-reviewing`` was not
#: passed. Distinct from the shape refusal below because they are
#: different problems: this one says the caller looks automated, that
#: one says the declaration does not describe a batch that ran.
EXIT_NOT_INTERACTIVE = 3

#: ``append_attended`` refused the declaration's shape or scope.
EXIT_REFUSED = 4


def _stdin_is_a_terminal() -> bool:
    """True when stdin is a TTY. A stdin that has been closed or
    replaced raises rather than answering, and an unanswerable question
    is treated as "not a terminal": the refusal is the safe direction,
    and a person hitting it can pass the flag.
    """
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.forge.attend",
        description="Declare the minutes one person spent reviewing one "
                    "batch of forge blocks.")
    p.add_argument("--author", required=True,
                   help="the person the minutes belong to")
    p.add_argument("--minutes", required=True, type=float,
                   help="minutes that person spent on the whole sitting")
    p.add_argument("--covers", required=True, nargs="+", metavar="BLOCK_ID",
                   help="block ids the sitting covered; they must all have "
                        "run, and all under the same grant")
    p.add_argument("--source", default="declared", choices=ATTENDED_SOURCES,
                   help="declared = an estimate stood behind, measured = a "
                        "number taken off a clock (default: declared)")
    p.add_argument("--grant-entry", default=None,
                   help="optional cross-check: the grant anchor the covered "
                        "blocks ran under, refused if it disagrees with the "
                        "block index")
    p.add_argument("--attended-log", default=None, type=Path,
                   help=f"default {DEFAULT_ATTENDED_LOG}")
    p.add_argument("--block-index", default=None, type=Path,
                   help=f"default {DEFAULT_BLOCK_INDEX}")
    p.add_argument("--i-am-a-human-reviewing", action="store_true",
                   dest="human",
                   help="required when stdin is not a terminal, unless "
                        "--writer machine is given. It asserts that a "
                        "person spent these minutes; it does not prove it, "
                        "and nothing here can.")
    p.add_argument("--writer", default=None, choices=ATTENDED_WRITERS,
                   help="machine marks this declaration as one an "
                        "automated process wrote rather than a person "
                        "reviewing (BL-5). Such a row writes without "
                        "--i-am-a-human-reviewing and stdin need not be a "
                        "terminal, and every block it covers reads as "
                        "unreviewed -- it does not count toward the "
                        "leverage ratio.")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(
        list(sys.argv[1:]) if argv is None else list(argv))

    if (not _stdin_is_a_terminal() and not args.human
            and args.writer is None):
        print(
            "[attend] refused: stdin is not a terminal, so this looks like "
            "an automated caller.\n"
            "         An attended declaration is a HUMAN'S CLAIM about "
            "minutes a human spent;\n"
            "         it is the denominator of the grant's leverage ratio "
            "and the code cannot\n"
            "         check it. If a person really did spend these minutes, "
            "re-run with\n"
            "         --i-am-a-human-reviewing (spec "
            "FORGE_SPEC_2026-09-01.md, Clause E\n"
            "         amendment of 2026-09-07). If nobody reviewed this and "
            "the row should say\n"
            "         so, re-run with --writer machine instead (BL-5).",
            file=sys.stderr)
        return EXIT_NOT_INTERACTIVE

    attended_log = args.attended_log or DEFAULT_ATTENDED_LOG
    block_index = args.block_index or DEFAULT_BLOCK_INDEX
    try:
        path = append_attended(
            attended_log, author=args.author, minutes=args.minutes,
            source=args.source, covers=args.covers,
            grant_entry=args.grant_entry, block_index=block_index,
            writer=args.writer)
    except AttendedSourceError as exc:
        print(f"[attend] refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    print(f"[attend] wrote {args.minutes} min by {args.author} over "
          f"{len(args.covers)} block(s) to {path}")
    # The reading each covered block now gets, printed so the person who
    # just declared the minutes sees what those minutes bought before
    # they walk away, rather than discovering it in a cycle receipt.
    for block in args.covers:
        r = read_block_leverage(block, attended_log=attended_log,
                                block_index=block_index)
        print(f"           {block}: run_lock {r['run_lock_hours']} h, "
              f"attended {r['attended_hours']} h, ratio {r['ratio']}, "
              f"ratio_ok {r['ratio_ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
