from controlsvg.codec import BOS_TOKEN_ID, EOS_TOKEN_ID
from controlsvg.recovery import complete_path_prefix

B = 152064
M, L, C, XY = B + 3, B + 4, B + 5, B + 8
F = B + 40011 + 2
PATH = [M, XY, XY, L, XY + 10, F]


def test_trim_incomplete_trailing_path():
    raw = [BOS_TOKEN_ID] + PATH + PATH + [M, XY, XY, C, XY, XY]
    kept, info = complete_path_prefix(raw)
    assert kept == PATH + PATH
    assert info["complete_paths"] == 2
    assert info["dropped_suffix_tokens"] == 6
    assert info["recovered_prefix"]


def test_retain_complete_paths_without_eos():
    kept, info = complete_path_prefix(PATH + PATH)
    assert kept == PATH + PATH
    assert info["dropped_suffix_tokens"] == 0
    assert not info["terminated"]


def test_eos_does_not_keep_unfinished_path():
    kept, info = complete_path_prefix(PATH + [M, XY, XY, L, XY, EOS_TOKEN_ID])
    assert kept == PATH
    assert info["terminated"]
    assert info["dropped_suffix_tokens"] == 5


def test_empty_when_no_complete_path():
    kept, info = complete_path_prefix([M, XY, XY, L, XY])
    assert kept == []
    assert info["complete_paths"] == 0


def test_complete_sequence_unchanged():
    kept, info = complete_path_prefix([BOS_TOKEN_ID] + PATH + [EOS_TOKEN_ID])
    assert kept == PATH
    assert info["terminated"]
    assert not info["recovered_prefix"]
