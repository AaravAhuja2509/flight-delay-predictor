"""Windows reads text files as cp1252 unless told otherwise, which broke on airport names like 'Mayagüez'.
Every text read/write in the project must say encoding="utf-8"."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _calls(src: str, name: str):
    """Yield (call text, its top-level arguments with nested brackets removed)."""
    for m in re.finditer(re.escape(name) + r"\(", src):
        i, depth, top = m.end(), 1, []
        while depth and i < len(src):
            c = src[i]
            depth += {"(": 1, ")": -1}.get(c, 0)
            if depth == 1 and c not in "()":
                top.append(c)
            i += 1
        yield src[m.start():i], "".join(top)


def test_every_read_text_and_write_text_sets_utf8():
    bad = []
    for p in [*ROOT.glob("app/*.py"), *ROOT.glob("src/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py")]:
        src = p.read_text(encoding="utf-8")
        for name in (".read_text", ".write_text"):
            bad += [f"{p.name}: {c[:70]}" for c, top in _calls(src, name) if "encoding=" not in top]
    assert not bad, "missing encoding='utf-8':\n" + "\n".join(bad)

