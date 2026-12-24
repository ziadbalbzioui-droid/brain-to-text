import torch

from b2t.model import GRUDecoder, output_lengths


def make():
    torch.manual_seed(0)
    return GRUDecoder(n_days=3, n_units=32, n_layers=1, dropout=0.0, patch_size=14, stride=4).eval()


def test_output_lengths():
    assert output_lengths(torch.tensor([14, 17, 18, 100]), 14, 4).tolist() == [1, 1, 2, 22]


def test_shape_matches_output_lengths():
    logits = make()(torch.randn(2, 100, 512), torch.tensor([0, 1]))
    assert logits.shape == (2, 22, 41)


def test_causal():
    """The future must not change the past: this decoder has to be usable in real time."""
    model, day = make(), torch.tensor([0])
    x = torch.randn(1, 100, 512)
    y = x.clone()
    y[:, 60:] += 1.0
    n = int(output_lengths(torch.tensor([60]), 14, 4))
    a, b = model(x, day), model(y, day)
    assert torch.allclose(a[:, :n], b[:, :n], atol=1e-5)
    assert not torch.allclose(a[:, n:], b[:, n:], atol=1e-5)


def test_every_parameter_gets_a_gradient():
    model = make()
    model(torch.randn(3, 100, 512), torch.tensor([0, 1, 2])).square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())
