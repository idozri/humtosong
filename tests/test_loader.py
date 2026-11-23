from humtosong.loader import check_humtrans


def test_pairing(tmp_path):
    (tmp_path / "wav").mkdir()
    (tmp_path / "midi").mkdir()
    for s in ("a", "b"):
        (tmp_path / "wav" / f"{s}.wav").touch()
    (tmp_path / "midi" / "a.mid").touch()
    (tmp_path / "midi" / "c.mid").touch()
    r = check_humtrans(tmp_path)
    assert len(r.paired) == 1
    assert [p.stem for p in r.wav_without_midi] == ["b"]
    assert r.midi_without_wav == 1 and not r.ok
