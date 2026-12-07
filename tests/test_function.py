
import numpy as np

from mininn.tensor import Tensor
from mininn.function import Mul


def test_mul_forward():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    mul = Mul()
    z = mul(x, y)

    assert z.data.item() == 12.0
    assert z.requires_grad is True
    assert z.creator is mul


def test_mul_backward():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    mul = Mul()
    z = mul(x, y)

    grad_x, grad_y = mul.backward(np.array(1.0))

    assert np.allclose(grad_x, 4.0)
    assert np.allclose(grad_y, 3.0)


def test_mul_output_reference():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    mul = Mul()
    z = mul(x, y)

    assert mul.outputs[0]() is z
