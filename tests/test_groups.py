"""AIResQ frames without a time stamp in the file name are grouped by camera + capture hour."""
import aerial.bootstrap as bs


def test_undated_airesq_names():
    assert bs.undated_airesq(bs.cluster_of("airesq__DJI_0783_T.JPG", {}))
    assert not bs.undated_airesq(bs.cluster_of("airesq__DJI_20230512143010_0001_T.JPG", {}))
    assert not bs.undated_airesq("wisard/200704_Baker_FLIR_IR_1")


def test_group_of_keeps_dated_frames_and_merges_undated_ones(monkeypatch):
    seen = []

    def fake(rest):
        seen.append(rest)
        return ("M3T", "2023:05:12 14")

    monkeypatch.setattr(bs, "airesq_camera_hour", fake)
    dated = "airesq__DJI_20230512143010_0001_T.JPG"
    assert bs.group_of(dated, {}) == bs.cluster_of(dated, {})
    assert seen == []  # dated frames never read the image
    a = bs.group_of("airesq__DJI_0783_T.JPG", {})
    b = bs.group_of("airesq__DJI_0785_T.JPG", {})
    assert a == b == "airesq/M3T/2023:05:12 14"
    assert seen == ["DJI_0783_T.JPG", "DJI_0785_T.JPG"]
