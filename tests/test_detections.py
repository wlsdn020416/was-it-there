import numpy as np
import pytest

from wit.detections import select


def predictions(*items):
    output = np.zeros((1, 42, len(items)), dtype=np.float32)
    for index, (box, class_id, score) in enumerate(items):
        output[0, :4, index] = box
        output[0, 4 + class_id, index] = score
        output[0, 10:, index] = np.arange(32) - 16 + index
    return output


def test_decode_full_output_and_preserve_mask_coefficients():
    output = np.zeros((1, 42, 8400), dtype=np.float32)
    output[:, :, -1:] = predictions(((3, 635, 11, 20), 5, 0.75))
    output[0, 4, -1] = 0.6
    output.setflags(write=False)

    (class_id, score, box, coeff), = select(output)

    assert type(class_id) is int and class_id == 5
    assert type(score) is float and score == 0.75
    assert box == (0, 625, 8.5, 640)
    np.testing.assert_array_equal(coeff, np.arange(32) - 16)
    assert not np.shares_memory(coeff, output)


def test_stable_class_aware_nms_applies_global_limit_after_suppression():
    box = (30, 30, 10, 10)
    output = predictions(
        (box, 2, 0.8),
        (box, 4, 0.9),
        ((31, 30, 10, 10), 4, 0.9),
        ((50, 30, 10, 10), 4, 0.8),
        ((80, 30, 10, 10), 0, 0.7),
    )
    result = select(output, limit=3)
    assert [item[0] for item in result] == [4, 2, 4]
    for item, index in zip(result, [1, 0, 3], strict=True):
        np.testing.assert_array_equal(item[3], output[0, 10:, index])


def test_iou_boundary_and_greedy_suppression():
    output = predictions(*[((x, 10, 6, 6), 0, 0.5) for x in (10, 12, 14)])
    assert len(select(output, iou=0.5)) == 3
    assert [box[0] for _, _, box, _ in select(output, iou=0.49)] == [7, 11]


def test_clip_before_nms_and_skip_empty_boxes():
    output = predictions(
        ((-20, 10, 10, 10), 0, 1),
        ((10, 10, -5, -5), 0, 1),
        ((10, 10, 10, 0), 0, 1),
        ((0, 10, 20, 10), 0, 0.9),
        ((5, 10, 10, 10), 0, 0.8),
        ((639, 0, 6, 10), 1, 0.35),
        ((80, 80, 10, 10), 2, 0.34),
    )
    assert [item[2] for item in select(output)] == [(0, 5, 10, 15), (636, 0, 640, 5)]


def test_empty_and_default_limit():
    assert select(predictions()) == []
    output = predictions(*[((x, 10, 1, 1), 0, 0.5) for x in range(1, 25)])
    assert len(select(output)) == 20
    assert select(output, confidence=0.6) == []


@pytest.mark.parametrize("shape", [(42, 1), (2, 42, 1), (1, 41, 1), (1, 1, 42), (1, 42, 1, 1)])
def test_rejects_wrong_layout(shape):
    with pytest.raises(ValueError):
        select(np.zeros(shape))


@pytest.mark.parametrize("output", [None, [], np.zeros((1, 42, 1), dtype=int)])
def test_rejects_wrong_type(output):
    with pytest.raises(TypeError):
        select(output)


@pytest.mark.parametrize("channel,value", [(0, np.nan), (4, -0.01), (9, 1.01), (41, np.inf)])
def test_rejects_malformed_values(channel, value):
    output = np.zeros((1, 42, 1))
    output[0, channel, 0] = value
    with pytest.raises(ValueError):
        select(output)


@pytest.mark.parametrize("kwargs", [
    {"confidence": np.nan}, {"confidence": -1}, {"iou": 1.1}, {"limit": 0},
])
def test_rejects_out_of_range_options(kwargs):
    with pytest.raises(ValueError):
        select(predictions(), **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"confidence": True}, {"iou": "0.5"}, {"limit": False}, {"limit": 1.5},
])
def test_rejects_invalid_option_types(kwargs):
    with pytest.raises(TypeError):
        select(predictions(), **kwargs)
