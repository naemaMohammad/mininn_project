
import weakref

from mininn.tensor import Tensor
import numpy as np


def sum_to(array, shape):
    """
    Sum elements of an array to match a target shape.
    """

    array = np.asarray(array)
    shape = tuple(shape)

    # If shapes already match, no summation is needed.
    if array.shape == shape:
        return array

    # The input array cannot have fewer dimensions
    # than the target shape.
    if array.ndim < len(shape):
        raise ValueError("Cannot sum to a higher-dimensional shape.")

    # Sum leading dimensions that do not exist
    # in the target shape.
    leading_dims = array.ndim - len(shape)

    if leading_dims > 0:
        axes = tuple(range(leading_dims))
        array = array.sum(axis=axes)

    # Sum dimensions that were expanded from size 1.
    axes = tuple(
        axis
        for axis, (current, target) in enumerate(
            zip(array.shape, shape)
        )
        if target == 1 and current != 1
    )

    if axes:
        array = array.sum(axis=axes, keepdims=True)

    if array.shape != shape:
        raise ValueError("Cannot reduce array to the requested shape.")

    return array

class Function:
    """
    Base class for differentiable mathematical operations.
    """
# * dيدل على عدد متغير من المدخلات

    def __call__(self, *inputs):
        # 1. Extract raw NumPy arrays from input Tensors
        xs = [input.data for input in inputs]

        # 2. Execute the forward operation
        y = self.forward(*xs)

        # 3. Determine whether the output needs gradient tracking
        requires_grad = any(
            input.requires_grad for input in inputs
        )

        # 4. Wrap the result inside a Tensor
        output = Tensor(
            y,
            requires_grad=requires_grad
        )

        # 5. Save inputs for the backward pass
        self.inputs = inputs

        # 6. Connect the output to its creator
        if requires_grad:
            output.creator = self

        # 7. Keep weak references to outputs
        self.outputs = [weakref.ref(output)]

        return output

    def forward(self, *inputs):
        raise NotImplementedError(
            "Each Function subclass must implement forward()."
        )

    def backward(self, grad_output):
        raise NotImplementedError(
            "Each Function subclass must implement backward()."
        )
    



 
class Mul(Function):
    """
    Element-wise multiplication.
    """

    def forward(self, x0, x1):
        return x0 * x1

    def backward(self, grad_output):
     x0, x1 = self.inputs
 
     grad_x0 = grad_output * x1.data
     grad_x1 = grad_output * x0.data

     grad_x0 = sum_to(grad_x0, x0.shape)
     grad_x1 = sum_to(grad_x1, x1.shape)

     return grad_x0, grad_x1
    
