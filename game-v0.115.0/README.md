# Code for game v0.115.0

This tree adapts the v0.114.0 snapshot to [Slay the Spire 2 v0.115.0 public beta](https://store.steampowered.com/news/app/2868840/view/737064457493021249) (Steam build 27301894, public beta of 2026-12-10). It integrates the upstream v0.115.0 supplement (including the checkpoint-format, search, and opt-in `canonical_draw` fixes) together with this fork's engine/RL throughput optimizations, Windows portability & cache hardening, unit tests, and Japanese advisor tool (`tools/ja_advisor.py`). No released checkpoint was trained on v0.115.0, and this tree does not change or reproduce any paper result.

[中文版与验证记录](../zh/游戏更新v0.115.0/适配报告.md)

## What changed in the code (v0.114.0 → v0.115.0)

- **Headless startup (`GameShim.cs`).** `ModManager.Initialize` now calls `ModHelper.RecordLogPath()` (which calls Godot native APIs). Patched to NoOp in headless mode.
- **HP-loss hook signature (`DamagePreviewTiming`).** All 8 `Hook.ModifyHpLost` call sites (`Damage.cs`, `Candidates.cs`, `Cand29.cs`, `Characters/Defect.cs`, `Characters/Defect29.cs`, `Characters/Fool.cs`, `Characters/Ironclad.cs`) now pass `DamagePreviewTiming.Immediate` before `HpLossHookPhase.All`.
- **Melody API & mid-turn resets (`SteadyCadence` → `MelodyCmd.LoseAll`).**
  - `Memo.cs`: `MelodyCmd.Played{Wah,Cho,Ki}ThisTurn` → `Has{Wah,Cho,Ki}Melody`.
  - `Characters/Fool.cs`: `MelodyCmd.MelodiesThisTurn` → `MelodyCmd.MelodyCount`; added `MelodyResets(Player)` counting `MelodiesLostEntry` this turn.
  - `Gains26.cs`: `NewMelodyTags` now checks `!Played{Wah,Cho,Ki}` (matching `MelodyCmd.IsFirstPlayOfMelody` after `SteadyCadence` resets).
  - `Powers.cs` & `Relics.cs`: `LullabyPower+Data.paidCompletions` and `ConductorsBaton._triggeredCompletions` registered via `GameCompat.Field` and checked against `MelodyResets(player)` in `PowerUsed` / `UsedThisTurn`.
- **Fool card/power rules in observation (formats 26/27 & 29).**
  - `HarmonicShield` (`Characters/Fool.cs` `BlockGains`): reads `CalculatedBlockGains` (`1 + MelodyCount`).
  - `Optimism` (`Gains26.cs`, `Gains29.cs`): multiplies Sadness count by `DynamicVars.Cards` (`1`/`2`).
  - `SteadyCadence` (`Gains26.cs`, `Gains29.cs`, `Characters/Silent29.cs`): draws `MelodyCmd.MelodyCount(me)` without multiplying by `plays` on replay because `LoseAll` clears melodies on the first play.
  - `YahPower` (`Gains26.cs`, `Gains29.cs`): removed `triggeredThisTurn` cap (`YahPower+Data` deleted); gains `Amount * (rh + rd)`.
  - `DislikeYouPower` (`Gains26.cs`, `EndTurn.cs`, `Knap29.cs`) and `RainShot` replay (`Characters/Fool.cs`): treats `DislikeYouPower` as first-arrow-attack-only alongside `AimPower`/`QuietusPower`, and uses `perX[tgt]` on replays.
  - `ViolentChordPower` (`Characters/Fool.cs` `FoolPreview`, `Knap29.cs`): changed from all enemies to 1 random hittable enemy (deterministic only when `hittable.Count == 1`; expected value spread across enemies in `FoolPreview` when `> 1`).
- **Checkpoint observation formats, search fixes, and `canonical_draw`.**
  - Evaluators (`ability_test.py`, `sim_corpus.py`) use each checkpoint's recorded `obs_format` via `sts2rl/checkpoint_obs.py` (with `--obs-format` override validation).
  - Search simulation worlds strip training-only reset keys (`privileged`, `future_content`, `oracle`), record effective `rewards` and `keep_top` on every reseed, and support opt-in `--keep-top` with run provenance checks (`tools/future/run_provenance.py`).
  - Opt-in `canonical_draw` reset switch (`Engine/Obs/DrawTies.cs`, off by default) orders draw-pile ties by public token content only.
- **Catalog & vocabulary.** Added `engine/catalog/v0.115.0/catalog.json` (1,201 content prior columns with enchant+upgrade); `vocab.txt` 2,559 → 2,560 (`POWER.MOCK_AFTER_CARD_DRAWN_POWER` appended, all existing IDs unchanged). Frame layouts and format numbers are unchanged.

## Additional fork improvements

- **Clean-room engine & RL throughput optimizations (`PerfPatches.cs`, `Engine/Obs/`, `sts2rl/`).** Adds clean-room `HookListenerPool` (freeze + O(1) structural step stamp, skipping snapshots for async hooks), synchronous `HookDispatchFilter`, `ModelIdCache`, per-frame observation memoization, fast-path `Server.cs` step parsing, and actor/learner transfer optimizations (`torch.compile` tail-batch eager fallback).
- **Correctness & Windows portability hardening.** Explicit thread-static cache invalidation on `HeapSnapshot.Restore()`, `Branch.Apply()`, and `RunSession` boundaries; `[ThreadStatic]` observation format flags with `finally` cleanup; `Branch.Apply` `PlayerOdds` RNG rebinding; PPO zero-weight & Fused Adam resume guards; Windows native `VecEnv.recv_ready()` and `$(USERPROFILE)` MSBuild fallback.
- **Japanese real-game advisor (`tools/ja_advisor.py`).** Synchronizes a headless v0.115.0 engine with a retail run seed for step-by-step Japanese recommendations (`play` mode) or full-run Markdown walkthroughs (`solve` mode).

## Building and running

Use .NET 9 and Python 3.12 with NumPy and PyTorch. Prepare the DLLs and localization from **your own matching game installation** using the [root quick start](../README.md#quick-start-play-a-released-network), setting `V=v0.115.0`. See also [NOTICE](../NOTICE.md) for third-party licensing notes.

```bash
cd game-v0.115.0
# Build headless engine (pass -p:Sts2GameDir=... if your v0.115.0 game files are outside ~/.local/share/sls2/game/v0.115.0)
dotnet build engine/Sts2Headless -c Release -p:Sts2GameVersion=v0.115.0
dotnet engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll selfcheck 3

# Run pure-Python unit tests (no game binaries required)
pytest tests

# Run real-engine unit tests and search regressions
STS2_TEST_REAL_ENGINE=1 PYTHONPATH=python python -m unittest discover -s tests -v
python -m unittest discover -s tools -p 'test_*.py' -v

# Run Japanese advisor
python -I tools/ja_advisor.py
```

For example, after downloading and verifying the official project's `weights-v6` asset:

```bash
python -I tools/ability_test.py --character IRONCLAD \
  --ckpt ../weights/files_v6/ironclad_ema_v24782.pt \
  --asc 10-10 --runs 2 --envs 1 --seed-prefix UPDATE115 --out /tmp/ironclad-v115
```
