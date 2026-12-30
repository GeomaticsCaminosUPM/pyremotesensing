import numpy as np
import pytest

from pyremotesensing import clustering


def image():
    rng = np.random.default_rng(0)
    out = rng.normal(0, 0.01, (2, 30, 30))
    out[0, :10] += 1
    out[1, 10:20] += 1
    out[:, 20:] += 1
    return out.astype("float32")


def test_three_groups_are_found():
    settings = clustering.KMeansSettings(candidates=(2, 3, 4))
    result = clustering.fit_kmeans(image(), band_names=["a", "b"], settings=settings)
    assert result.n_clusters == 3
    blocks = [result.labels[0:10], result.labels[10:20], result.labels[20:]]
    assert len({b[0, 0] for b in blocks}) == 3 and all((b == b[0, 0]).all() for b in blocks)


def test_mask_and_nan_are_not_classified():
    data = image()
    data[0, 0, 0] = np.nan
    mask = np.ones((30, 30), bool)
    mask[1] = False
    result = clustering.fit_kmeans(data, mask, settings=clustering.KMeansSettings(n_clusters=3), diagnostics=False)
    assert result.labels[0, 0] == clustering.NODATA and (result.labels[1] == clustering.NODATA).all()
    assert result.diagnostics.empty
    spectra = clustering.cluster_spectra(data, result.labels)
    assert spectra["pixel_count"].sum() == 900 - 31


def test_minibatch_and_too_few_pixels():
    settings = clustering.KMeansSettings(n_clusters=3, max_training_pixels=100)
    assert type(clustering.fit_kmeans(image(), settings=settings).model).__name__ == "MiniBatchKMeans"
    with pytest.raises(ValueError):
        clustering.fit_kmeans(image()[:, :1, :2], settings=settings)


def test_align_and_assign():
    reference = np.array([[0, 0], [1, 1], [5, 5]])
    mapping = clustering.align_clusters(reference, reference[[2, 0, 1]])
    assert mapping == {0: 2, 1: 0, 2: 1}
    table = clustering.contingency_table([0, 0, 1, 1], ["x", "x", "y", "x"], 2, ["x", "y"])
    classes, ambiguous = clustering.assign_classes(table)
    assert classes == {0: "x", 1: "y"} and not ambiguous
    assert clustering.agreement_percent([0, 0, 1, 1], ["x", "x", "y", "x"], classes, ["x", "y"]) == 75
    assert clustering.remap(np.array([0, 1, -1]), classes, ["x", "y"]).tolist() == [0, 1, -1]


@pytest.mark.parametrize("mapping", [{0: "x"}, {0: "x", 1: "x"}, {0: "x", 1: "z"}])
def test_bad_mapping(mapping):
    with pytest.raises(ValueError):
        clustering.validate_mapping(mapping, 2, ["x", "y"])
