"""Render the 4 sample plays as a playbook page: output/playbook_demo.png
Run: ~/.venvs/playbook-tracker/bin/python src/make_demo_playbook.py"""
from pathlib import Path

from playbook.draw import playbook_page
from playbook.samples import ALL

out = Path(__file__).resolve().parent.parent / "output" / "playbook_demo.png"
playbook_page(ALL, out)
print(out)
