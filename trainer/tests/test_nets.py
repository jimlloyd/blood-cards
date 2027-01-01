"""The shape of the nets, and the names their weights are saved under."""
import pytest
import torch

from trainer.nets import NETS, Window

SHAPES = {
    "plain": {"net.0.weight": (64, 525), "net.0.bias": (64,), "net.2.weight": (64, 64), "net.2.bias": (64,),
              "net.4.weight": (260, 64), "net.4.bias": (260,)},
    "window12x2": {"look.weight": (16, 120), "look.bias": (16,), "join.weight": (16, 32), "join.bias": (16,),
                   "dense.weight": (64, 69), "dense.bias": (64,), "last.weight": (260, 64), "last.bias": (260,)},
}
WEIGHTS = {"plain": 54724, "window12x2": 23844}


@pytest.mark.parametrize("name", NETS)
def test_shapes_names_and_weight_count(name):
    net = NETS[name](64)
    assert {k: tuple(t.shape) for k, t in net.state_dict().items()} == SHAPES[name]
    assert sum(q.numel() for q in net.parameters()) == WEIGHTS[name]
    assert net(torch.rand(3, 525)).shape == (3, 52, 5)


@pytest.mark.parametrize("name", NETS)
def test_every_input_reaches_the_answers(name):
    torch.manual_seed(1)
    x = torch.rand(200, 525, requires_grad=True)
    NETS[name](64)(x).square().sum().backward()
    assert (x.grad.abs().sum(0) > 0).all()


def test_window_reads_all_four_suits_with_the_same_weights():
    torch.manual_seed(1)
    net, x = Window(64), torch.rand(6, 525)
    before = net.suits(x)
    assert before.shape == (6, 4, 16)
    for a, b in ((0, 1), (0, 3), (2, 3)):
        order = [0, 1, 2, 3]
        order[a], order[b] = b, a
        swapped = torch.cat([x[:, :520].view(6, 4, 130)[:, order].reshape(6, 520), x[:, 520:]], 1)
        torch.testing.assert_close(net.suits(swapped), before[:, order])
        assert not torch.allclose(before[:, a], before[:, b])


def test_window_looks_at_ranks_2_to_king_and_3_to_ace_in_order():
    """Works the features out again, one place at a time."""
    torch.manual_seed(1)
    net, x = Window(64), torch.rand(2, 525)
    for suit in range(4):
        cards = x[:, 130 * suit:130 * suit + 130]
        low, high = (torch.relu(cards[:, 10 * r:10 * r + 120] @ net.look.weight.T + net.look.bias) for r in (0, 1))
        want = torch.relu(torch.cat([low, high], 1) @ net.join.weight.T + net.join.bias)
        torch.testing.assert_close(net.suits(x)[:, suit], want)
