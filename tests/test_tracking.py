from stampix.tracking import TrackRegistry


def test_unique_count_requires_min_hits():
    reg = TrackRegistry(min_hits=3)
    for t in range(3):
        ids = [1, 2] if t < 2 else [1]
        reg.update(t, ids, [(0, 0)] * len(ids))
    assert reg.unique_count == 1  # ID 2 was a 2-frame flicker
    assert reg.current_count == 1


def test_trail_is_bounded_and_stale_tracks_pruned():
    reg = TrackRegistry(min_hits=1, trail_length=4, max_age_frames=2)
    for t in range(10):
        reg.update(t, [7], [(t, t)])
    assert len(reg.tracks[7].history) == 4
    for t in range(10, 14):
        reg.update(t, [], [])
    assert 7 not in reg.tracks
    assert reg.unique_count == 1  # confirmed people are remembered
