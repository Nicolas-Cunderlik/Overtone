import sys

from overtone.utils.logging_config import ensure_std_streams


def test_missing_streams_become_usable_and_existing_ones_are_kept(monkeypatch):
    existing = sys.stderr
    monkeypatch.setattr(sys, "stdout", None)
    ensure_std_streams()
    assert sys.stdout.isatty() in (True, False)
    print("discarded")
    assert sys.stderr is existing

    monkeypatch.setattr(sys, "stderr", None)
    ensure_std_streams()
    sys.stderr.write("discarded")
