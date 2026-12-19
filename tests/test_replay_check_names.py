"""`scripts/replay_check.py` resolves every global its functions read.

The file needs tapes that are not in the repo, so nothing here can run
its `main`. It shipped calling `replaying_core_hash` without importing
it, which fails only once the tapes are found. Delete that import and
this fails by name.
"""
import builtins
import dis
import types

import scripts.replay_check as rc


def _codes(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _codes(const)


def test_every_global_a_function_reads_exists():
    missing = set()
    for fn in vars(rc).values():
        if not isinstance(fn, types.FunctionType) or fn.__module__ != rc.__name__:
            continue
        for code in _codes(fn.__code__):
            for ins in dis.get_instructions(code):
                if ins.opname == "LOAD_GLOBAL" and not (
                        hasattr(rc, ins.argval) or hasattr(builtins, ins.argval)):
                    missing.add(f"{code.co_name}: {ins.argval}")
    assert not missing, sorted(missing)
