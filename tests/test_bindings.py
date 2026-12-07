"""Real-boundary tests for the widened dgm_engine PyO3 surface.

Every assertion here runs against the compiled extension and hand-computed
values; SafeTensors tests write real files under tmp_path and read them back
with the independent `safetensors` package.
"""

import math

import pytest

dgm_engine = pytest.importorskip("dgm_engine")


def _scalar(tensor) -> float:
    data = tensor.get_data()
    return float(data[0])


def test_surface_exports():
    for name in (
        "Tensor",
        "Linear",
        "SGD",
        "Adam",
        "TransformerBlock",
        "Tokenizer",
        "Embedding",
        "Labels",
        "MSELoss",
        "CrossEntropyLoss",
        "SoftmaxCrossEntropyLoss",
        "CrossEntropyLogitsLoss",
        "NLLLoss",
        "load_safetensors",
        "save_safetensors",
    ):
        assert hasattr(dgm_engine, name), f"dgm_engine.{name} is missing"


def test_embedding_lookup_matches_weight_rows():
    emb = dgm_engine.Embedding(5, 3)
    out = emb.forward(dgm_engine.Tensor([0.0, 2.0], [2]))
    assert out.shape == [2, 3]

    weight = emb.weight.numpy()
    rows = out.numpy()
    for position, index in enumerate((0, 2)):
        assert rows[position] == pytest.approx(weight[index].tolist(), abs=1e-6)


def test_cross_entropy_logits_matches_hand_computation():
    logits = dgm_engine.Tensor([0.0, 1.0, 2.0], [1, 3])
    target = dgm_engine.Tensor([0.0, 0.0, 1.0], [1, 3])
    loss = dgm_engine.CrossEntropyLogitsLoss().forward(logits, target)

    # -log(softmax([0,1,2])[2]) = log(1 + e + e^2) - 2
    expected = math.log(1.0 + math.e + math.e**2) - 2.0
    assert _scalar(loss) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_nll_loss_matches_cross_entropy():
    logits = dgm_engine.Tensor([0.0, 1.0, 2.0], [1, 3])
    target = dgm_engine.Tensor([0.0, 0.0, 1.0], [1, 3])
    log_probs = logits.log_softmax(-1)
    nll = dgm_engine.NLLLoss().forward(log_probs, target)

    expected = math.log(1.0 + math.e + math.e**2) - 2.0
    assert _scalar(nll) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_mse_loss_is_a_mean():
    prediction = dgm_engine.Tensor([1.0, 2.0, 3.0], [1, 3])
    target = dgm_engine.Tensor([1.0, 1.0, 1.0], [1, 3])
    loss = dgm_engine.MSELoss().forward(prediction, target)

    # ((0)^2 + (1)^2 + (2)^2) / 3
    assert _scalar(loss) == pytest.approx(5.0 / 3.0, rel=1e-6)


def test_save_and_load_safetensors_roundtrip(tmp_path):
    weights = dgm_engine.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    payload = dgm_engine.save_safetensors({"weight": weights}, {"format": "dgm-test"})
    assert isinstance(payload, (bytes, bytearray))

    path = tmp_path / "weights.safetensors"
    path.write_bytes(payload)

    # Read back with Tensor Engine's loader (through the binding).
    loaded = dgm_engine.load_safetensors(path.read_bytes())
    assert loaded["weight"].shape == [2, 2]
    assert loaded["weight"].numpy().tolist() == [[1.0, 2.0], [3.0, 4.0]]

    # And with the independent Python SafeTensors package, proving the bytes
    # are a real archive rather than a DGM-private encoding.
    from safetensors.numpy import load_file

    arrays = load_file(str(path))
    assert arrays["weight"].tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_save_safetensors_rejects_non_tensors():
    with pytest.raises(Exception):
        dgm_engine.save_safetensors({"bad": [1.0, 2.0]})


def test_numpy_interop_roundtrip():
    numpy = pytest.importorskip("numpy")
    array = numpy.arange(6, dtype="float32").reshape(2, 3)

    tensor = dgm_engine.Tensor.from_numpy(array)
    assert tensor.shape == [2, 3]
    back = tensor.numpy()
    assert back.dtype == numpy.float32
    assert numpy.array_equal(back, array)

    # Arithmetic stays on the tensor graph, and .numpy() reflects it.
    squared = tensor.mul(dgm_engine.Tensor.from_numpy(array))
    assert numpy.array_equal(squared.numpy(), array * array)


def test_load_safetensors_transposes_dotted_weight_keys(tmp_path):
    # Tensor Engine's loader transposes two-dimensional tensors whose name
    # ends in ".weight" into [in, out] layout (PyTorch checkpoints store
    # [out, in]). Plain names, and non-2-D tensors, are left untouched.
    weights = dgm_engine.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
    payload = dgm_engine.save_safetensors({"linear.weight": weights})
    path = tmp_path / "linear.safetensors"
    path.write_bytes(payload)

    plain = dgm_engine.load_safetensors(path.read_bytes())
    assert plain["linear.weight"].shape == [2, 3]

    transposed = dgm_engine.load_safetensors(path.read_bytes(), transpose=True)
    assert transposed["linear.weight"].shape == [3, 2]
    assert transposed["linear.weight"].numpy().tolist() == [
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0],
    ]
    # The internal layout marker must never leak into the Python dict.
    assert "__weight_layout__" not in transposed
