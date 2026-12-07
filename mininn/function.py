
import weakref

from mininn.tensor import Tensor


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

        return grad_x0, grad_x1
   
