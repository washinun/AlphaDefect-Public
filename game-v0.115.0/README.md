# Code for game v0.115.0 (public beta of 2026-12-10, commit `5b7e59a8`)

Slay the Spire 2 v0.115.0 updates balance and mechanics for the Fool (reworked Steady Cadence with mid-turn melody reset, Harmonic Shield multi-hit block, Optimism multi-draw per Sadness, Violent Chord random single-target, Yah unlimited per-turn energy, Lullaby / Conductor's Baton per-cycle completion tracking, Tune rework, Show Off / Ki Verse / Dislike You persistence) and the Necrobinder (Fear converted to Skill, Death March / Sculpting Strike / Blight Strike / Sow adjustments), nerfs Fossil Stalker's SuckPower to ignore pets, adds `DamagePreviewTiming` to HP-loss hooks, and adds `ModHelper.RecordLogPath` during `ModManager.Initialize`.

This folder is `game-v0.114.0/` adapted to v0.115.0.

## What changed in the code (v0.114.0 → v0.115.0)

- **Headless startup (`GameShim.cs`).** `ModManager.Initialize` now calls `ModHelper.RecordLogPath()` (which calls Godot native APIs). Patched to NoOp in headless mode.
- **HP-loss hook signature (`DamagePreviewTiming`).** All 8 `Hook.ModifyHpLost` call sites (`Damage.cs`, `Candidates.cs`, `Cand29.cs`, `Characters/Defect.cs`, `Characters/Defect29.cs`, `Characters/Fool.cs`, `Characters/Ironclad.cs`) now pass `DamagePreviewTiming.None` before `HpLossHookPhase.All`.
- **Melody API & mid-turn resets (`SteadyCadence` → `MelodyCmd.LoseAll`).**
  - `Memo.cs`: `MelodyCmd.Played{Wah,Cho,Ki}ThisTurn` → `Has{Wah,Cho,Ki}Melody`.
  - `Characters/Fool.cs`: `MelodyCmd.MelodiesThisTurn` → `MelodyCmd.MelodyCount`; added `MelodyResets(Player)` counting `MelodiesLostEntry` this turn.
  - `Gains26.cs`: `NewMelodyTags` now checks `!Played{Wah,Cho,Ki}` (matching `MelodyCmd.IsFirstPlayOfMelody` after `SteadyCadence` resets).
  - `Powers.cs` & `Relics.cs`: `LullabyPower+Data.paidCompletions` and `ConductorsBaton._triggeredCompletions` registered via `GameCompat.Field` and checked against `MelodyResets(player)` in `PowerUsed` / `UsedThisTurn`.
- **Fool card/power rules in observation (formats 26/27 & 29).**
  - `HarmonicShield` (`Characters/Fool.cs` `BlockGains`): reads `CalculatedBlockGains` (`1 + MelodyCount`).
  - `Optimism` (`Gains26.cs`, `Gains29.cs`): multiplies Sadness count by `DynamicVars.Cards` (`1`/`2`).
  - `SteadyCadence` (`Gains26.cs`, `Gains29.cs`, `Characters/Silent29.cs`): no longer multiplied by `plays` on replay because `LoseAll` clears melodies on the first play.
  - `YahPower` (`Gains26.cs`, `Gains29.cs`): removed `triggeredThisTurn` cap (`YahPower+Data` deleted); gains `Amount * (rh + rd)`.
  - `ViolentChordPower` (`Characters/Fool.cs` `FoolPreview`, `Knap29.cs`): changed from all enemies to 1 random hittable enemy (deterministic only when `hittable.Count == 1`; expected value spread across enemies in `FoolPreview` when `> 1`).
- **Catalog & vocabulary.** Added `engine/catalog/v0.115.0/catalog.json` (1,201 content prior columns with enchant+upgrade); `vocab.txt` 2,559 → 2,560 (`POWER.MOCK_AFTER_CARD_DRAWN_POWER` appended, all existing IDs unchanged). Frame layouts and format numbers are unchanged.

## Checks

| Check | Result |
|---|---|
| Build (`dotnet build -c Release`) | 0 errors (same 4 existing nullable warnings) |
| `selfcheck 3` | 187 `GameCompat` entries (62 patches), 0 missing; 6 characters × 20 runs (incl. format 29): 0 exceptions, 0 stalls, 0 out-of-vocabulary keys |
| `gains26_probe.py` (Fool, 100 fights, fmt 27 & fmt 29) | feature 12: 26/26; feature 13: 228/231 (only random tarot effects) |
| `gains26_probe.py` targeted v0.115.0 deck (`OPTIMISM`, `STEADY_CADENCE`, `YAH`, `MOTIF`, etc., 60 fights) | feature 12: 38/38 (100%); 0 mismatches on `STEADY_CADENCE`/`MOTIF`/`YAH`/`TRICK_SHOT` |
| Targeted v0.115.0 block & C10 probe (`HARMONIC_SHIELD`, `LULLABY`, `VIOLENT_CHORD`, `STEADY_CADENCE` + `CONDUCTORS_BATON`, 50 fights) | Block 432/432 (`HARMONIC_SHIELD` 252/252); C10 100% on `HARMONIC_SHIELD`/`LULLABY`/`STEADY_CADENCE`/`VIOLENT_CHORD`/`CHO_LIMBS`/`KI_HOP` |
| `pred_probe.py` (Fool 150 fights; Necrobinder 100 fights) | Fool end-of-turn 1,004/1,007 (MAE 0.019), block 922/924; Necrobinder end-of-turn 706/706 (MAE 0.0) |
| `glow27_probe.py` (Fool, 60 fights) | Red 957/957, Gold 1,980/1,980 (0 disagreements) |
| State cloning (`clone-test`) | `roundtrip combat` 30 fights (654 frames) 0 differ; `roundtrip run` 12 runs (796 frames) 0 differ; `audit combat` 12 fights PASS |
| Released checkpoints (all 5 in `weights/`) | All load with feature-name realignment (`1195 → 1201` / `1072 → 1201`), identical with or without stored `content_names` |
