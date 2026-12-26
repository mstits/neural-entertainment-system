# Emulator audio

The emulator generates audio from the running game. The desktop app does
not need a directory of songs, external playback files or a separate
music library. The [pre-migration design](../docs/AUDIO_IMPLEMENTATION.md)
describes an earlier system.

```mermaid
flowchart TD
    APU["Pulse, triangle, noise and DMC"] --> PCM["Emulator samples"]
    Cart["Mapper expansion audio"] --> PCM
    PCM --> Ring["Per-instance buffers"]
    Ring --> Mixer["Resample and mix"]
    GUI["Mode, volume and intensity"] --> Mixer
    Mixer --> Output["cpal stereo output"]
```

- [APU](../nes_core/src/apu.rs) handles the console channels. The
  [mapper modules](../nes_core/src/mapper/) include MMC5, VRC6, Namco 163,
  Sunsoft 5B and VRC7 audio. The [design record](../docs/design/expansion_audio_2026-12-18.md)
  describes the expansion work.
- The [Rust mixer](../nes_core/src/audio.rs) resamples input, buffers
  separate emulator instances and handles underruns. Its five-channel
  pan matrix applies when separate channel streams are available.
- The [Python wrapper](../src/audio/ram_music.py) controls the mixer
  and forwards PCM. Start with `make gui` from the project root to test
  interactive playback. The [GUI checklist](../tests/GUI_CHECKLIST.md)
  covers manual controls.

The headless Zelda controllers observe playfield pixels. Audio is absent
from their input and from the visual milestone checks.
