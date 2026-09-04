# Zelda Level 1 exhibition: entrance-mint attempt, 2026-09-03

**Result: still BLOCKED on the pre-registration's §4.** No Level 1 entrance
root state was minted in the 20 minutes budgeted for it, so the registered
search **did not start**. Nothing in this directory is a room-graph
measurement of Level 1, and no claim moved: `README.md` and `CLAIMS.md` are
untouched by this commit.

What did land is a receipt for the attempt, and it is worth more than the
null: two detector false positives caught by the frame, a positive control
that passes, and a stated reason the negative result is weak.

Tree measured: HEAD `9a11c18a4c198c156e37677ea7172a163c119790`. Working tree
clean before the work started (`git status --porcelain` empty, no
`.git/index.lock`). Load average at launch is in `loadavg_2026-09-03.txt`
(4.34 on 16 cores); passes ran on 12 to 14 workers.

## Where this stops, and why

`reports/.../2026-09-03-resolve/ZELDA_L1_PREREG_2026-09-03.md` §4 fixes the
root before any compute: a Level 1 entrance save state, its tape from a named
committed root, `rom_sha256`, both state sha256s, the tape sha256, and a frame
witness showing the dungeon HUD panel with the grey overworld minimap absent.
"A run rooted anywhere else is not this target and may not be reported as it."

No such state exists in the tree, re-checked here rather than assumed.
`roms_state_census_2026-09-03.txt` loads every `*zelda*.state.bin` under
`roms/` and prints its HUD map-panel signature. Every state that deserializes
reads `hud_sig=e7f5`, the overworld signature; four fail to deserialize at
all. There is no dungeon state to root on, so the run has no root.

## Re-derived rather than quoted

`profile_identity_2026-09-03.json`. The room-identity `config_sha` was
recomputed by calling `room_fp_config_sha` over
`configs/zelda_l1_roomgraph.yaml`'s own `solve.room_fp` block on this tree:
**`f2783324`**, matching the value the pre-registration pins. Also read off
the landed file: `reward_id: generic`, `level_key: []`, `lives: None`, `hud`
band `[[0,256],[1024,1280]]`, `settle: 14`. Profile sha256
`d9d33b0e6b150766c4f8065f8deb8e3ff7eaa81c68ef4f749ba3241357a287c1`.

## Method

Four passes, all rooted at the committed `roms/zelda_start.state.bin`
(sha256 `dc862c5ab8497234d2d423fc59340bbbb1bfc880c76756e9b020d08e49eee0b2`)
against ROM `Legend of Zelda, The (USA) (Rev A).nes` (sha256
`89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e`). Every
state reached keeps its full action tape from that root, so any root minted
would have been re-derivable from the tape and the ROM alone, as §4 requires.

**The dungeon test is frame-derived.** `hud_sig` is a 2-byte blake2b of the
HUD map-panel tiles of nametable 0 (tile rows 2..6, columns 2..11) read from
`peek_nametables()`, a hardware surface. The overworld grey minimap and a
dungeon map panel are different tiles, so the test separates "in a dungeon"
from "on the overworld or in a cave" without reading a system-RAM byte. It is
the §4 witness computed instead of eyeballed.

**RAM steers, and only steers.** `$00EB` (screen index) and `$0010` (mode)
deduplicate visited screens; pass 3 and 4 add `$0070` (Link's x, one of the
two coordinates re-derived by this project's own differential, receipted at
`docs/receipts/rediscovery/zelda_coordinates_2026-08-26.json`) as closed-loop
feedback for a column-by-column drive. None of them enters the profile, the
cell key, or any claim, and a minted root would still have had to pass the §4
frame checklist before it counted.

| pass | detector | macros | wall | screens found | verdict |
|---|---|---|---|---|---|
| 1 `mint_pass1_coarse.json` | `$0606 != 0` | coarse | 88.8 s | 23 | false positive, banked |
| 2 `mint_pass2_frame_detector.json` | HUD tile signature | coarse + 8px lateral | 175.6 s | 23 | no dungeon |
| 3 `mint_pass3_sweep.json` | HUD tile signature | closed-loop column sweep | 134.4 s | 23 | false positive, banked |
| 4 `mint_pass4_sweep_death_excluded.json` | HUD tile signature, death excluded | closed-loop column sweep | 88.8 s | 15 | no dungeon |

## The two false positives, and what caught them

Both were caught by looking at the frame, not by the detector agreeing with
itself. This is the part of the attempt worth keeping.

**Pass 1: `$0606` is not the level number.** The RAM detector fired at 96
frames from the root and the search stopped and banked a "win". The frame it
banked (`pass1_false_positive_frame.png`, raw-frame sha256
`1011d6053e21a0b6eb3c177285960782c490c8a0f20cc845530bea84b3ffe911`) is the
overworld start screen with Link standing at the sword-cave mouth: grey
minimap present, no `LEVEL-1` label, not a dungeon. Loading that same state
and stepping 120 frames further reads `$0606 = 0` again, so the byte is
transient here. Had the frame not been read, the target would have been voided
before the search started, by its own §4 rule. Passes 2 to 4 use the frame.

**Pass 3: the death menu is not a dungeon either.** The frame detector fired
on `hud_sig=5007` at screen `0x19`. The frame
(`pass3_false_positive_gameover_frame.png`, raw-frame sha256
`d7cddb47d4ee1b7d769fa3c87df439d541ac437105d9b589711f86301d88a87c`) is the
CONTINUE / SAVE / RETRY death menu. Link had run out of hearts, and the death
screen also stops matching the overworld HUD signature. Pass 4 adds the
measured death signature to an exclusion set (`DEATH_SIGS = {"5007"}`,
measured from that state, not guessed) and re-runs. `death_nodes` is now a
reported column.

Naming both here because the same shape, a detector that fires on the wrong
thing, is how a bad root gets minted, and a bad root is how a whole
registration is voided silently.

## Positive control: the sweep can enter an entrance

`positive_control_2026-09-03.json` and `positive_control.py`. The obvious way
this attempt could be worthless is that the walker cannot enter anything at
all, in which case "found no dungeon" measures nothing. Tested directly on a
known entrance: from the committed root on the start screen, drive Link to
each x column in 4px steps (54 columns) and push up, watching the **full**
2 KB nametable hash rather than the HUD band.

* 8 of 54 columns changed the screen; 4 distinct new nametables.
* Columns 60 and 64 land at `$00EB` still `0x77`, x 112, y 141, on a
  nametable that is not the start screen. The frame
  (`positive_control_cave_frame.png`, raw-frame sha256
  `2414ace1acc7fb2a54760ef345d96742d107ca28b635a6b1be3d31bbcec7b55c`) is the
  **inside of the sword cave**, 340 frames of tape from the root (tape sha256
  `ad67ac14da15fe26ad0af5491af6d596d0f3c34c306b9bca693c740e7c256aa8`).
* `any_hud_change` is **false** across all 8. A cave keeps the grey overworld
  minimap, visible in that frame, so the HUD detector correctly does not fire
  on a cave.

So the walker enters entrances, and the detector correctly ignores caves.

**What is still uncontrolled, and it matters:** there is no positive control
that the HUD detector fires on a *dungeon*, because no dungeon frame exists
anywhere in this tree to test it against. The negative result below is
therefore weaker than it looks: it is consistent with "the sweep never reached
a dungeon mouth" and also with "it entered one and the detector missed it".
Anyone continuing this should mint one dungeon frame by any means first, purely
as a detector control, before trusting another negative sweep.

## Deepest screen reached

The screen-index encoding was measured, not assumed: from the root, holding
`left` for 300 frames moves `$00EB` `0x77 -> 0x76` and `right` moves it
`0x77 -> 0x78`, so the low nibble is the column and the high nibble the row.
Holding `up` or `down` leaves it at `0x77`; the start screen has no direct
north or south exit.

Passes 1 to 3 each reached **23 distinct overworld screens**, rows `0x1` to
`0x7`, columns `0x3` to `0x8`, and each **did reach screen `0x37`**, four rows
north of the start screen and the screen the search was steered toward. Pass 3
swept all 23 with 27 x columns in both vertical directions (1,242 controlled
entry attempts) and entered no dungeon. Pass 4's phase A exhausted its frontier
early at 15 screens and swept those (810 attempts), also with no dungeon.

That is the deepest result this attempt supports. It is a statement about where
the walker went, not about where Level 1 is, and per the pre-registration's F1
wording it is not evidence about the game.

## What is not measured

`rooms`, room-graph depth, inventory events, the Triforce witness: all
unmeasured. The run they come from did not start. No tape was saved, nothing
was banked, the Mesen gate was never approached.

## The STALLED rule, read rather than assumed

`stall_rule_reading_2026-09-03.json`, re-derived by importing
`src/forge/stall.py` on this tree rather than quoting a report.

The `elapsed_s` floor **did land**: `MIN_MEMBER_ELAPSED_S = 3600`, from the
FORGE_SPEC addendum of 2026-09-03, Clause A. Two consequences, both worth
stating before anyone runs this target short:

1. **In-run.** `archive_verdict` replays `update_stall` over a live child's
   `progress.jsonl` tail. With no run there is no tail, and the verdict is
   `UNMEASURED`. Not `ADVANCING`, and not `STALLED`.
2. **Campaign.** A run shorter than 3,600 s contributes **no** terminal
   reading to `campaign_verdict`, whatever its progress looked like. A
   40-minute run is 2,400 s, under the floor by 1,200 s, so it could not have
   made a wall read STALLED even if its room graph had frozen in the first
   minute. Any short run of this target is mute on the STALLED question by
   construction, and reporting "it did not read STALLED" about one would be
   reporting the floor, not the search.

Other constants re-derived on this tree: `FROZEN_WINDOWS_MAX = 12`,
`EFFORT_MIN_STEPS = 250000`, `MIN_TERMINAL = 3`.

## Reproducing

`mint_search.py` (passes 1 and 2), `mint_sweep.py` (passes 3 and 4) and
`positive_control.py` are the scripts as run, copied here verbatim. Each takes
a wall budget and a worker count and writes its census JSON. Full run logs are
`logs_mint_pass2.log`, `logs_mint_pass3.log`, `logs_mint_pass4.log`.
