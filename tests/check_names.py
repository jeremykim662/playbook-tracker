"""Check every sample play gets the name a coach would give it.
Run: ~/.venvs/playbook-tracker/bin/python tests/check_names.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from playbook.names import name_play
from playbook.samples import ALL

bad = 0
for play in ALL:
    got, routes = name_play(play)
    ok = got == play["expect"]
    bad += not ok
    print(("ok  " if ok else "FAIL"), got, "" if ok else f"(expected {play['expect']})", sorted(routes.values()))
sys.exit(bad)
