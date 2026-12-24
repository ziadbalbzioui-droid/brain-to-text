import torch

from b2t.decode import ctc_collapse, greedy_decode


def test_collapse():
    assert ctc_collapse([0, 1, 1, 0, 2, 2, 0]) == [1, 2]
    assert ctc_collapse([0, 0]) == []


def test_blank_separates_a_real_repeat():
    assert ctc_collapse([1, 0, 1]) == [1, 1]


def test_greedy_ignores_padding():
    path = torch.tensor([[1, 1, 0, 2, 3, 3]])
    logits = torch.nn.functional.one_hot(path, 41).float()
    assert greedy_decode(logits, torch.tensor([4])) == [[1, 2]]
