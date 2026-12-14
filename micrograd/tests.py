import math
import random
import matplotlib.pyplot as plt
from value import Value
from mlp import MLP


def test_neuron_gradients():
    x1 = Value(2.0)
    w1 = Value(-3.0)
    x2 = Value(0.0)
    w2 = Value(1.0)
    b = Value(6.8813735870195432)

    x1w1 = x1 * w1
    x2w2 = x2 * w2
    x1w1x2w2 = x1w1 + x2w2
    n = x1w1x2w2 + b
    e = (2 * n).exp()
    o = (e - 1) / (e + 1)

    o.backward()
    expected = {"o": 0.7071067, "x1": -1.5, "x2": 0.5, "w1": 1.0, "w2": 0.0, "b": 0.5}
    got = {
        "o": o.data,
        "x1": x1.grad,
        "x2": x2.grad,
        "w1": w1.grad,
        "w2": w2.grad,
        "b": b.grad,
    }
    for k in expected:
        assert math.isclose(got[k], expected[k], rel_tol=1e-6, abs_tol=1e-9), (
            k,
            got[k],
            expected[k],
        )
    return {
        "o": o.data,
        "x1": x1.grad,
        "x2": x2.grad,
        "w1": w1.grad,
        "w2": w2.grad,
        "b": b.grad,
    }


def test_exp_matches_with_tanh():
    def grads(use_tanh):
        x = Value(0.8867)
        n = x * 1.0
        o = n.tanh() if use_tanh else ((2 * n).exp() - 1) / ((2 * n).exp() + 1)
        o.backward()
        return o.data, x.grad

    tanh_o, tanh_g = grads(True)
    exp_o, exp_g = grads(False)
    assert math.isclose(tanh_o, exp_o)
    assert math.isclose(tanh_g, exp_g)


def test_stable_tanh():
    assert math.isclose(Value(400.0).tanh().data, 1)
    assert math.isclose(Value(-400.0).tanh().data, -1)


def test_reflected_ops():
    a = Value(10.0)
    b = 15 - a  # 15 - 10 = 5
    c = 30 / b  # 30 / 5 = 6
    c.backward()
    assert math.isclose(b.data, 5)
    assert math.isclose(c.data, 6)
    assert math.isclose(a.grad, 1.2)


def test_node_accumulates():
    a = Value(4.0)
    b = a * a + a  # 2a + 1 =  2 * 4 + 1 = 9
    b.backward()
    assert a.grad == 9


def test_values_with_pytorch():
    try:
        import torch
    except ImportError:
        print("torch not installed")
        return
    x1_t = torch.tensor(2.0, requires_grad=True, dtype=torch.double)
    w1_t = torch.tensor(-3.0, requires_grad=True, dtype=torch.double)
    x2_t = torch.tensor(0.0, requires_grad=True, dtype=torch.double)
    w2_t = torch.tensor(1.0, requires_grad=True, dtype=torch.double)
    b_t = torch.tensor(6.8813735870195432, requires_grad=True, dtype=torch.double)

    o_t = (x1_t * w1_t + x2_t * w2_t + b_t).tanh()
    o_t.backward()
    got_t = {
        "o": o_t.data.item(),
        "x1": x1_t.grad.item(),
        "x2": x2_t.grad.item(),
        "w1": w1_t.grad.item(),
        "w2": w2_t.grad.item(),
        "b": b_t.grad.item(),
    }
    micro = test_neuron_gradients()
    for k in micro:
        assert math.isclose(got_t[k], micro[k], rel_tol=1e-6, abs_tol=1e-9), (
            k,
            got_t[k],
            micro[k],
        )


def test_training_reduces_loss():
    random.seed(42)
    model = MLP(3, [4, 4, 1])
    params_len = (3 * 4) + 4 + (4 * 4) + 4 + (4 * 1) + 1
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    losses = []
    for k in range(20):
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        for p in model.parameters():
            p.data += -0.05 * p.grad
        losses.append(loss.data)
    assert losses[-1] < losses[0]
    assert len(model.parameters()) == params_len
    return losses
    # y = [loss.data for loss in losses]

    # plt.plot(y, label="Micrograd")
    # plt.xlabel("Epoch")
    # plt.ylabel("Loss")
    # plt.legend()
    # plt.show()

if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("passed: ", t.__name__)
