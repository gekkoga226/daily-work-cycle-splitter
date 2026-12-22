import sys
import numpy as np
import pytest

from tas_proto import tas_extract
from tas_proto.rfdetr_pose import PoseORT


def test_decode_zero_and_two_people():
    model = PoseORT.__new__(PoseORT)
    model.meta = {'num_select': 100}
    boxes = np.full((1, 100, 4), .5, dtype=np.float32)
    logits = np.full((1, 100, 2), -20, dtype=np.float32)
    points = np.zeros((1, 100, 34, 8), dtype=np.float32)
    points[..., 4] = points[..., 6] = 2
    assert model.decode((boxes, logits, points), (100, 200), .5)['xy'].shape == (0, 17, 2)
    logits[0, :2, 1] = 20
    result = model.decode((boxes, logits, points), (100, 200), .5)
    assert result['xy'].shape == (2, 17, 2)
    assert result['boxes'].shape == (2, 4)


def test_reject_invalid_keypoints():
    model = tas_extract.RFModels.__new__(tas_extract.RFModels)
    class Bad:
        def predict(self, *args, **kwargs):
            return {'boxes': np.ones((2, 4)), 'detection_confidence': np.ones(2),
                    'xy': np.ones((2, 16, 2)), 'keypoint_confidence': np.ones((2, 16))}
    model.model = Bad()
    with pytest.raises(ValueError, match='keypoints'):
        model.detect_all(np.zeros((10, 10, 3)))


def test_default_body7(monkeypatch):
    captured = []
    monkeypatch.setattr(tas_extract, 'extract', lambda *args: captured.append(args))
    monkeypatch.setattr(sys, 'argv', ['tas-extract', 'timeline.json'])
    tas_extract.main()
    assert captured[0][-1] == 'body7'
