"""Cross-directory C# reseed replay regression.

Run with an installed game using:
    python tools/test_live_reseed_engine.py /path/to/Sts2Headless.dll
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2env.env import EngineError, Sts2Env
from sts2env.protocol import parse


def ask(env, **req):
    env._proc.send(req)
    return env._proc.recv()


def run(dlls, scratch):
    # Check omitted and both explicit boolean values with each sentinel setting.
    for marker, source in dlls.items():
        for setting in (None, False, True):
            effective = marker if setting is None else setting
            options = {} if setting is None else {"rewards": setting}
            reset = dict(op="reset", mode="run", character="FOOL", obs_format=27, ascension=10,
                         seed="PR2REWARD1", replay=[0, 0, 0, 0], reseed=77, snapshot=0, **options)
            logfile = scratch / "reseed-test.log"
            with logfile.open("wb") as err, Sts2Env(dll=source, log=err, engine="csharp") as env:
                ask(env, **reset)
                ask(env, op="restore", slot=0, reseed=106, keep_top=True, **options)
                frame = parse(ask(env, op="reseed", seed=107, **options))
                try:
                    ask(env, op="invalid-test-op")
                except EngineError as exc:
                    if "invalid-test-op" not in str(exc):
                        raise
                else:
                    raise AssertionError("Expected diagnostic error")
            records = [json.loads(line.split(" ", 1)[1]) for line in logfile.read_text().splitlines()
                       if line.startswith("[error-detail] ")]
            assert len(records) == 1, logfile.read_text()
            note = records[0]
            assert json.loads(note["reset"])["rewards"] is effective, note
            assert note["actions"] == [
                {"reseed": 106, "keep_top": 1, "rewards": effective},
                {"reseed": 107, "rewards": effective},
            ], note
            # Recreate from the logged reset and tape using the opposite marker.
            with Sts2Env(dll=dlls[not marker], engine="csharp") as env:
                ask(env, **json.loads(note["reset"]))
                for action in note["actions"]:
                    actual = parse(ask(env, op="reseed", seed=action["reseed"],
                                       rewards=action["rewards"], keep_top=bool(action.get("keep_top"))))
            assert actual.tok_ints.tolist() == frame.tok_ints.tolist()
            assert actual.tok_feats.tolist() == frame.tok_feats.tolist()
            print(f"PASS marker={marker} request={setting} recorded={effective}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    dll = parser.parse_args().dll.resolve()
    with tempfile.TemporaryDirectory(prefix="live-reseed-engine-") as directory:
        root = Path(directory)
        dlls = {}
        for marker in (False, True):
            folder = root / str(marker)
            folder.mkdir()
            for suffix in (".dll", ".deps.json", ".runtimeconfig.json"):
                shutil.copyfile(dll.with_suffix(suffix), folder / dll.with_suffix(suffix).name)
            if marker:
                (folder / "reseed_rewards.on").touch()
            dlls[marker] = folder / dll.name
        run(dlls, root)


if __name__ == "__main__":
    main()
