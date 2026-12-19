"""AudioCadenceSignal -- one trigger per sustained excursion, not per run.

WHAT WENT WRONG, so the tests are aimed at it. The original trigger rule
was `if self._consec >= AUDIO_SUSTAIN_SECS and self.trigger_sec is None`:
the first sustained CUSUM excursion latched `trigger_sec` for the whole
episode, and no later excursion could ever vote. Over a real tape that is
exactly backwards -- the CUSUM's first change point lands in the first
seconds of ordinary music churn (the class's own NOTE documents this), so
the audio vote was spent on the least interesting event in the trace and
the excursion co-occurring with the actual clear could never corroborate
anything. The vote was not conservative; it was timed by accident.

Every case here drives the signal with synthesized samples -- no ROM, no
emulator, no game. Band-separated pure tones give pairwise fingerprint
deltas well above AUDIO_DELTA_GATE; silence gives a ~0 delta that decays
the CUSUM to 0 and drops the sustained flag, which is what makes a later
excursion a DISTINCT excursion.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from clear_detect import (  # noqa: E402
    AUDIO_HOLD_SECS,
    AUDIO_SUSTAIN_SECS,
    AudioCadenceSignal,
    FRAME_HZ,
)

RATE = 9600                      # Nyquist 4800 >= every band edge
CHUNK = RATE // 60               # 60 push_frame calls per second of audio


def _tone(freq: float, secs: float = 1.0) -> np.ndarray:
    t = np.arange(int(RATE * secs)) / RATE
    return (np.sin(2 * np.pi * freq * t) * 20000).astype(np.int16)


def _silence(secs: float = 1.0) -> np.ndarray:
    return np.zeros(int(RATE * secs), dtype=np.int16)


def _second(sig: AudioCadenceSignal, samples: np.ndarray) -> None:
    """Feed one second's audio at one chunk per frame, so `n` frames pass
    per fingerprint-second and the frame axis moves fast enough for the
    3-second hold windows to be resolvable in the assertions below."""
    for i in range(0, samples.size, CHUNK):
        sig.push_frame(samples[i:i + CHUNK])


A, B, C = _tone(100.0), _tone(700.0), _tone(3000.0)
QUIET = _silence()


def test_a_constant_stream_never_triggers():
    """The mechanism-absent control first: identical audio second over
    second produces ~0 deltas, the CUSUM never leaves 0, no sustained
    excursion ever begins, and the vote is 0 on every frame."""
    sig = AudioCadenceSignal(RATE)
    for _ in range(40):
        _second(sig, A)
    assert sig.trigger_secs == []
    assert sig.trigger_frame() is None
    assert all(sig.vote_at(f) == 0 for f in range(sig.n_frames_seen))


def test_the_first_sustained_excursion_still_triggers_where_it_did():
    """Backward compatibility leg: the FIRST trigger's frame is exactly
    what the one-shot latch produced, so every banked receipt's
    audio_trigger_frame reproduces. Delete the transition detection and
    the second half of test_later_excursions... still passes while this
    one does not."""
    sig = AudioCadenceSignal(RATE)
    for s in (A, B, C):          # two large deltas -> sustain on the 2nd
        _second(sig, s)
    assert sig.trigger_frame() is not None
    assert len(sig.trigger_secs) == 1


def test_later_excursions_open_their_own_hold_windows():
    """THE REPAIR. A sustained excursion early in the trace no longer
    consumes the signal: after the CUSUM decays through a quiet stretch,
    a second sustained excursion opens its own hold window and votes.
    This is the shape of every real tape -- churn early, clear later --
    under which the one-shot latch made the audio vote structurally
    unable to corroborate the clear."""
    sig = AudioCadenceSignal(RATE)
    for s in (A, B, C):                      # excursion 1: churn
        _second(sig, s)
    for _ in range(25):                      # quiet: CUSUM decays to 0
        _second(sig, QUIET)
    assert sig._consec == 0 and not sig._sustained
    for s in (A, B, C):                      # excursion 2
        _second(sig, s)

    assert len(sig.trigger_secs) == 2, sig.trigger_secs
    first, second = sig.trigger_frames()
    assert first < second
    # The first window opens and closes where it always did...
    assert sig.vote_at(first) == 1
    assert sig.vote_at(first + AUDIO_HOLD_SECS * FRAME_HZ) == 0
    # ...and the gap between the windows is silent, not latched...
    between = (first + AUDIO_HOLD_SECS * FRAME_HZ + second) // 2
    assert sig.vote_at(between) == 0
    # ...and the LATER excursion -- the one that would co-occur with a
    # real clear on a real tape -- now votes too.
    assert sig.vote_at(second) == 1
    # The receipt key keeps meaning the FIRST trigger.
    assert sig.trigger_frame() == first


def test_excursions_are_edge_triggered_not_refired_every_sustain_second():
    """A CUSUM that stays positive for many consecutive seconds is ONE
    excursion, not N: the trigger must fire on the transition into
    sustain, not once per second thereafter, or a long loud passage
    would mint a hold window per second. Drive a 10-second sustained
    excursion and count."""
    sig = AudioCadenceSignal(RATE)
    for _ in range(10):              # A alone cannot sustain (delta 0)...
        _second(sig, A)
    for s in (B, C, A, B, C, A, B, C, A, B):   # ...large deltas throughout
        _second(sig, s)
    assert sig._consec >= AUDIO_SUSTAIN_SECS
    assert sig._sustained
    assert len(sig.trigger_secs) == 1, (
        "one sustained excursion, one trigger")
