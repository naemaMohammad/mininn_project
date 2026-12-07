
from mininn.tensor import Tensor

def test_tensor_creation():
    x = Tensor([2.0, 3.0], requires_grad=True)

    assert x.data.tolist() == [2.0, 3.0]
    assert x.requires_grad is True
    assert x.grad is None
    assert x.creator is None
    assert x.shape == (2,)
    assert x.ndim == 1


def test_scalar_tensor():
    x = Tensor(5.0)

    assert x.data.item() == 5.0
    assert x.shape == ()
    assert x.ndim == 0
