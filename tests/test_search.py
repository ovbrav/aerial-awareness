"""Search maths: the lost-person prior reproduces the published rings, and two-look confirmation."""
import numpy as np

from aerial.search.fusion import fuse, status_of
from aerial.search.prior import check_against_sarenv
from aerial.search.sim import Detection


def test_prior_matches_koester_rings():
    c = check_against_sarenv()
    for got, want in zip(c["this_project"], c["target"]):
        assert abs(got - want / 100 if want > 1 else got - want) < 0.06, c


def _det(t, drone, pass_id, x=0.0):
    return Detection(t, drone, pass_id, np.array([x, 0.0]), 0.8, "person")


def test_one_blip_is_noise():
    assert status_of([_det(0, 0, 0)])[0] == "noise"


def test_one_look_is_a_candidate():
    assert status_of([_det(0, 0, 0), _det(1, 0, 0)])[0] == "candidate"


def test_two_drones_confirm():
    dets = [_det(0, 0, 0), _det(1, 0, 0), _det(5, 1, 0), _det(6, 1, 0)]
    assert status_of(dets)[0] == "confirmed"


def test_same_drone_needs_a_gap():
    quick = [_det(0, 0, 0), _det(1, 0, 0), _det(10, 0, 1), _det(11, 0, 1)]
    later = [_det(0, 0, 0), _det(1, 0, 0), _det(40, 0, 1), _det(41, 0, 1)]
    assert status_of(quick)[0] == "candidate"
    assert status_of(later)[0] == "confirmed"


def test_fusion_merges_by_place_not_by_identity():
    near = [_det(0, 0, 0, 0.0), _det(1, 0, 0, 5.0)]
    far = [_det(0, 1, 0, 200.0)]
    places = fuse(near + far)
    assert sorted(p.n_dets for p in places) == [1, 2]
