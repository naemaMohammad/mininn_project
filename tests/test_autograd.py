
import numpy as np
import pytest

from mininn.tensor import Tensor
from mininn.function import Mul


def test_backward_through_two_operations():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=True)
    w = Tensor(4.0, requires_grad=True)

    a = Mul()(x, y)
    z = Mul()(a, w)

    assert z.data.item() == 24.0

    z.backward()

    assert np.allclose(x.grad, 12.0)
    assert np.allclose(y.grad, 8.0)
    assert np.allclose(w.grad, 6.0)


def test_gradient_accumulation():
    x = Tensor(3.0, requires_grad=True)

    z = Mul()(x, x)

    z.backward()

    # z = x * x
    # dz/dx = x + x = 2*x = 6
    assert np.allclose(x.grad, 6.0)


def test_backward_with_vector():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = Tensor([4.0, 5.0], requires_grad=True)

    z = Mul()(x, y)

    z.backward(np.array([1.0, 1.0]))

    assert np.allclose(x.grad, [4.0, 5.0])
    assert np.allclose(y.grad, [2.0, 3.0])


def test_non_scalar_requires_gradient():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = Mul()(x, x)

    with pytest.raises(ValueError):
        y.backward()


def test_gradient_shape_must_match():
    x = Tensor([2.0, 3.0], requires_grad=True)
    y = Mul()(x, x)

    with pytest.raises(ValueError):
        y.backward(np.array([1.0]))
        
def test_tensor_multiplication_operator():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    z = x * y

    assert z.data.item() == 12.0

    z.backward()

    assert np.allclose(x.grad, 4.0)
    assert np.allclose(y.grad, 3.0)

def test_tensor_multiplication_with_constant():
    x = Tensor(3.0, requires_grad=True)

    z = x * 5

    assert z.data.item() == 15.0

    z.backward()

    assert np.allclose(x.grad, 5.0)


def test_constant_multiplication_with_tensor():
    x = Tensor(3.0, requires_grad=True)

    z = 5 * x

    assert z.data.item() == 15.0

    z.backward()

    assert np.allclose(x.grad, 5.0)    

def test_mul_broadcasting_backward():
    x = Tensor([[1.0], [2.0]], requires_grad=True)
    y = Tensor([10.0, 20.0, 30.0], requires_grad=True)

    z = x * y

    assert z.shape == (2, 3)

    z.backward(np.ones((2, 3)))

    assert np.allclose(
        x.grad,
        [[60.0], [60.0]]
    )

    assert np.allclose(
        y.grad,
        [3.0, 3.0, 3.0]
    )


def test_mul_scalar_broadcasting_backward():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    z = x * y

    z.backward(np.ones(3))

    assert np.allclose(x.grad, 6.0)
    assert np.allclose(y.grad, [2.0, 2.0, 2.0])    

def test_mul_broadcasting_matrix_vector_backward():
    x = Tensor(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0]],
        requires_grad=True
    )

    y = Tensor([2.0, 3.0, 4.0], requires_grad=True)

    z = x * y

    assert z.shape == (2, 3)

    z.backward(np.ones((2, 3)))

    assert np.allclose(
        x.grad,
        [[2.0, 3.0, 4.0],
         [2.0, 3.0, 4.0]]
    )

    assert np.allclose(
        y.grad,
        [5.0, 7.0, 9.0]
    )    