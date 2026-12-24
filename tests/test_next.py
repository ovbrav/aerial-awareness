"""Rescue model experiment: sampling rules of build_next.py and the definitions in next_checks.py."""
import numpy as np
import pytest

from aerial.build_next import fill, spaced, split_equally
from aerial.next_checks import _merge, airesq_date, warm_fill, wisard_session


def test_spaced_is_even_distinct_and_complete():
    assert spaced(10, 5) == [0, 2, 4, 6, 8]
    assert spaced(3, 5) == [0, 1, 2]
    idx = spaced(1081, 676)
    assert len(idx) == len(set(idx)) == 676 and idx[0] == 0 and idx[-1] < 1081


def test_split_equally_gives_remainder_to_first():
    assert split_equally(4058, list("abcdef")) == {"a": 677, "b": 677, "c": 676, "d": 676, "e": 676, "f": 676}


def test_fill_shares_shortfall():
    assert fill(10, {"a": 1, "b": 10, "c": 10}) == {"a": 1, "b": 5, "c": 4}
    out = fill(100, {"a": 5, "b": 20, "c": 200})
    assert out == {"a": 5, "b": 20, "c": 75}
    with pytest.raises(SystemExit):
        fill(100, {"a": 10, "b": 10})


def test_session_and_date_keys():
    assert wisard_session("wisard__200910_Carnation_FLIR_IR_3__x.jpg") == "200910_Carnation_FLIR"
    assert wisard_session("wisard__200910_Carnation_FLIR_IR_7__y.jpg") == "200910_Carnation_FLIR"
    assert wisard_session("wisard__210924_FHL_Enterprise_IR_0402__z.jpg") == "210924_FHL_Enterprise"
    assert airesq_date("airesq__DJI_20240528142734_0056_T.JPG") == "20240528"


def test_warm_fill_on_a_synthetic_person():
    arr = np.full((100, 100), 50, np.uint8)
    arr[40:60, 45:50] = 200          # warm spot 5 wide, 20 high
    w, h = warm_fill(arr, [40, 30, 20, 40])  # labelled box 20 x 40 around it
    assert w == pytest.approx(5 / 20) and h == pytest.approx(20 / 40)
    assert warm_fill(arr, [10, 10, 3, 10]) is None  # under 4 px wide: skipped
    flat = np.full((50, 50), 80, np.uint8)
    assert warm_fill(flat, [10, 10, 10, 10]) == (0.0, 0.0)


def test_merge_by_size():
    whole = [{"bbox": [0, 0, 20, 20], "score": 0.9}, {"bbox": [0, 0, 4, 4], "score": 0.8}]
    tiles = [{"bbox": [0, 0, 30, 30], "score": 0.7}, {"bbox": [0, 0, 5, 5], "score": 0.6}]
    m = _merge(whole, tiles)
    assert [x["score"] for x in m] == [0.9, 0.6]


def test_write_refuses_repeats_and_stale_links(tmp_path):
    from aerial.build_next import write
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"x"), b.write_bytes(b"y")
    e = {"name": "x.jpg", "target": str(a), "w": 4, "h": 4, "boxes": [], "source": "s"}
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        write(out, [e, dict(e)])
    write(out, [e])
    write(out, [e])  # same build again is fine
    with pytest.raises(SystemExit):
        write(out, [dict(e, target=str(b))])  # existing link points elsewhere
    with pytest.raises(SystemExit):
        write(out, [dict(e, name="y.jpg")])  # x.jpg left over from the earlier build


def test_near_copy_step1_matches_build_core_and_rule_logic(tmp_path):
    from PIL import Image
    from aerial.build_core import dhash
    from aerial.near_copy import dhash8, features, passes, scores
    rng = np.random.default_rng(0)
    p = tmp_path / "x.png"
    Image.fromarray(rng.integers(0, 255, (64, 80), dtype=np.uint8)).save(p)
    assert dhash8(p) == dhash(p)
    f = features(p)
    s = scores(f, f)
    assert s == {"d8": 0, "dhash16": 0, "hpcorr": pytest.approx(1.0)}
    assert passes(s, None) and passes(s, {"method": "dhash16", "t": 10}) and passes(s, {"method": "hpcorr", "t": 0.5})
    assert not passes(dict(s, d8=5), None)
    assert not passes(dict(s, hpcorr=0.2), {"method": "hpcorr", "t": 0.5})
