import mido

from humtosong.reference import (
    build_reference_set,
    choose_canonical,
    parse_id,
    same_melody,
    split_overlap,
)


def make_midi(path, pitches, tpb=480):
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    for p in pitches:
        tr.append(mido.Message("note_on", note=p, velocity=64, time=0))
        tr.append(mido.Message("note_off", note=p, velocity=0, time=tpb))
    mid.save(path)


def test_parse_id():
    q = parse_id("F04_0055_0001_2_DD")
    assert (q.person, q.song, q.repetition, q.variant) == ("F04", "0055_0001", "2", "DD")
    assert parse_id("F01_0005_0001_1").variant == ""


def test_choose_canonical_prefers_original():
    assert choose_canonical(["F01_0001_0001_1_D", "F02_0001_0001_1", "M03_0001_0001_1_DD"]) == "F02_0001_0001_1"
    assert choose_canonical(["M03_0001_0001_1_DD", "F01_0001_0001_1_D"]) == "F01_0001_0001_1_D"


def test_same_melody_ignores_transposition_and_tick_resolution(tmp_path):
    make_midi(tmp_path / "a.mid", [72, 74, 76], tpb=480)
    make_midi(tmp_path / "b.mid", [60, 62, 64], tpb=1024)
    make_midi(tmp_path / "c.mid", [60, 63, 64], tpb=480)
    assert same_melody(tmp_path / "a.mid", tmp_path / "b.mid")
    assert not same_melody(tmp_path / "a.mid", tmp_path / "c.mid")


def test_build_reference_set_dedups_and_flags_inconsistent(tmp_path):
    make_midi(tmp_path / "F01_0001_0001_1.mid", [72, 74])
    make_midi(tmp_path / "M01_0001_0001_1_D.mid", [60, 62])
    make_midi(tmp_path / "F01_0002_0001_1.mid", [60, 62])
    make_midi(tmp_path / "F02_0002_0001_1.mid", [60, 65])  # different melody
    ref, bad = build_reference_set(tmp_path)
    assert sorted(ref) == ["0001_0001", "0002_0001"]
    assert ref["0001_0001"].stem == "F01_0001_0001_1"
    assert bad == ["0002_0001"]


def test_split_overlap():
    keys = {
        "TRAIN": ["F01_0001_0001_1", "F01_0002_0001_1"],
        "VALID": ["F01_0003_0001_1"],
        "TEST": ["F01_0001_0001_2", "F01_0004_0001_1", "F02_0004_0001_1"],
    }
    r = split_overlap(keys)
    assert r["TEST"]["songs"] == 2 and r["TEST"]["songs_in_train"] == 1
    assert r["TEST"]["queries"] == 3 and r["TEST"]["queries_in_train"] == 1
    assert r["VALID"]["songs_in_train"] == 0
    assert r["TEST_vs_VALID_songs_shared"] == 0
