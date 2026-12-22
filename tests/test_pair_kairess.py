import numpy as np

from wit import pair_kairess as pk


def test_pair_features_distinguish_direction_and_cosine():
    pair = np.array([[[1, 0], [0, 2]], [[1, 1], [1, 1]]])
    assert np.allclose(pk.changes(pair), [[1, 1.5, 0.5, 1], [0, 0, 1, 1]])


def test_encoder_comparison_keeps_only_common_non_dino_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(pk, "ROOT", tmp_path)
    for name in pk.NAMES:
        np.savez(
            tmp_path / f"dev-{name}.npz",
            indices=np.array([[0, 1], [1, 0]]),
            pooled=np.arange(2 * 2560).reshape(2, 2560),
        )
    base = np.arange(34).reshape(2, 17)
    features = pk.inputs(base, "dev")
    assert np.array_equal(
        features["kairess"][:, :9], base[:, [0, 3, 4, 5, 12, 13, 14, 15, 16]]
    )
    assert np.array_equal(features["both"][:, :17], base)
    assert np.array_equal(features["both"][:, 17:], features["kairess"][:, 9:])
    assert features["twin"].shape == (2, 1280)
    assert np.array_equal(*features["twin"])


def test_external_transform_uses_integer_center_and_translation(tmp_path, monkeypatch):
    from PIL import Image

    for slot in ("before", "after"):
        Image.new("RGB", (1918, 1280)).save(tmp_path / f"example-{slot}.jpg")
    monkeypatch.setattr(pk.pm, "crops", lambda before, after, box, matrix: matrix)
    (matrix,) = pk.external_pairs(
        [{"tag": "example"}], {"example": [0, 0, 1, 1]}, tmp_path
    )
    assert np.allclose(
        matrix, [[1 / 0.96, 0, -53 / (0.96 * 1918)], [0, 1 / 0.96, -34 / (0.96 * 1280)]]
    )
