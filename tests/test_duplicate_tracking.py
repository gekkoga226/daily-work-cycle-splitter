import numpy as np

from tas_proto.tracking import Tracker


def candidates():
    boxes = np.array([[0., 0, 100, 200], [10., 5, 90, 110]])
    xy = np.zeros((2, 17, 2))
    xy[:, 5] = [30, 30]
    xy[:, 6] = [70, 30]
    xy[:, 11] = [35, 100]
    xy[:, 12] = [65, 100]
    conf = np.zeros((2, 17))
    conf[:, [5, 6, 11, 12]] = .9
    return boxes, xy, conf


def run(second_shift=0, missing=False):
    boxes, xy, conf = candidates()
    tracker = Tracker()
    tracker.update(boxes[:1], np.array([.9]), 0)
    xy[1, :, 0] += second_shift
    if missing:
        conf[1, 11:] = 0
    log = []
    result = tracker.update(boxes, np.array([.9, .7]), 1, xy=xy, conf=conf,
                            duplicate_mode='skeleton', decision_log=log.append)
    return result, log


def test_duplicate_does_not_create_new_id():
    result, log = run()
    assert result == {0: 1}
    assert log[0]['decision'] == 'suppress'


def test_distinct_skeleton_creates_id():
    result, log = run(second_shift=50)
    assert result == {0: 1, 1: 2}
    assert log[0]['decision'] == 'new_id'


def test_missing_joints_create_id():
    result, log = run(missing=True)
    assert result == {0: 1, 1: 2}
    assert log[0]['references'][0]['reason'] == 'insufficient_joints'


def test_no_reference_at_start_keeps_both_candidates():
    boxes, xy, conf = candidates()
    result = Tracker().update(boxes, np.array([.9, .7]), 0, xy=xy, conf=conf,
                              duplicate_mode='skeleton')
    assert result == {0: 1, 1: 2}


def test_candidate_larger_than_reference_is_not_contained():
    from tas_proto.tracking import duplicate_evidence
    boxes, xy, conf = candidates()
    duplicate, reason, _ = duplicate_evidence(boxes[0], xy[0], conf[0], boxes[1], xy[1], conf[1])
    assert not duplicate
    assert reason == 'containment'


def test_candidate_matching_another_existing_track_is_not_suppressed():
    boxes, xy, conf = candidates()
    tracker = Tracker()
    tracker.update(boxes, np.array([.9, .7]), 0)
    # Both existing tracks have observations; a third candidate overlaps track 2.
    more_boxes = np.vstack([boxes[0], boxes[1], boxes[1]])
    more_xy = np.concatenate([xy[:1], xy[1:2], xy[1:2]])
    more_conf = np.concatenate([conf[:1], conf[1:2], conf[1:2]])
    result = tracker.update(more_boxes, np.array([.9, .8, .7]), 1, xy=more_xy,
                            conf=more_conf, duplicate_mode='skeleton')
    assert 3 in result.values()
