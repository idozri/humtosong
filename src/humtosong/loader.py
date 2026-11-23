"""Index datasets and check every wav has its MIDI.

Usage:  python -m humtosong.loader [humtrans|mirqbsh|all]
Exit code 1 if any dataset has wavs without MIDI (or is missing/empty).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .paths import HUMTRANS, MIRQBSH


@dataclass
class Report:
    name: str
    wavs: int = 0
    midis: int = 0
    paired: list[tuple[Path, Path]] = field(default_factory=list)
    wav_without_midi: list[Path] = field(default_factory=list)
    midi_without_wav: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.wavs > 0 and not self.wav_without_midi

    def summary(self) -> str:
        if self.error:
            return f"{self.name}: ERROR - {self.error}"
        s = (f"{self.name}: {self.wavs} wav, {self.midis} midi, {len(self.paired)} paired, "
             f"{len(self.wav_without_midi)} wav WITHOUT midi, {self.midi_without_wav} midi without wav")
        for p in self.wav_without_midi[:10]:
            s += f"\n    missing midi for {p}"
        return s


def _index(root: Path, pattern: str) -> list[Path]:
    return sorted(root.rglob(pattern)) if root.exists() else []


def _pair(r: Report, wavs: list[Path], mids: list[Path]) -> Report:
    r.wavs, r.midis = len(wavs), len(mids)
    by_stem = {m.stem: m for m in mids}
    used = set()
    for w in wavs:
        m = by_stem.get(w.stem)
        if m is None:
            r.wav_without_midi.append(w)
        else:
            r.paired.append((w, m))
            used.add(m)
    r.midi_without_wav = len(set(mids) - used)
    return r


def check_humtrans(root: Path = HUMTRANS) -> Report:
    """HumTrans: wav and midi share a stem (e.g. F01_0005_0001_1)."""
    r = Report("humtrans")
    wavs, mids = _index(root / "wav", "*.wav"), _index(root / "midi", "*.mid*")
    if not wavs or not mids:
        r.error = f"no wavs ({len(wavs)}) or midis ({len(mids)}) under {root}"
        return r
    return _pair(r, wavs, mids)


def check_mirqbsh(root: Path = MIRQBSH) -> Report:
    """MIR-QBSH: waveFile/yearX/personY/<songId>.wav pairs with midiFile/<songId>.mid.

    NOTE: layout recalled from the original corpus; unverified (download failed).
    """
    r = Report("mirqbsh")
    wavs, mids = _index(root, "*.wav"), _index(root, "*.mid*")
    if not wavs or not mids:
        r.error = f"no wavs ({len(wavs)}) or midis ({len(mids)}) under {root}"
        return r
    return _pair(r, wavs, mids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="all", choices=["humtrans", "mirqbsh", "all"])
    args = ap.parse_args(argv)
    checks = {"humtrans": check_humtrans, "mirqbsh": check_mirqbsh}
    names = list(checks) if args.which == "all" else [args.which]
    reports = [checks[n]() for n in names]
    for r in reports:
        print(r.summary())
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
