
import numpy as np


class Tensor:
    """
    A container for numerical data and automatic differentiation metadata.
    """
# self يشير الى كائن ال tensorالجديد
#data البيانات التي مررناها
#requires_grad يحدد هل نريد تتبع التدرجات 

    def __init__(self, data, requires_grad=False):
        # 1. Store the numerical data as a NumPy array
        self.data = np.asarray(data)

        # 2. Store whether gradients should be tracked
        self.requires_grad = requires_grad

        # 3. Gradient is not calculated yet
        self.grad = None

        # 4. No operation created this Tensor initially
        self.creator = None
# property تستخدم حتى نصل الى المعلومة كأنها خاصية لا كأنها تابع يحتاج الى استدعاء

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def __repr__(self):
        return (
            f"Tensor(data={self.data}, "
            f"grad={self.grad}, "
            f"requires_grad={self.requires_grad})"
        )
   
    def backward(self, grad=None):
        """
        Compute gradients using reverse-mode automatic differentiation.
        """

        # A tensor without a creator is a leaf tensor.
        if self.creator is None:
            return

        # If no initial gradient is supplied, the output
        # must be a scalar.
        if grad is None:
            if self.data.size != 1:
                raise ValueError(
                    "grad must be provided for non-scalar tensors."
                )

            grad = np.ones_like(self.data, dtype=float)

        else:
            grad = np.asarray(grad)

            if grad.shape != self.data.shape:
                raise ValueError(
                    "The shape of grad must match the tensor shape."
                )

        # Initialize the gradient of the output.
        self.grad = grad

        # Build the computational graph in topological order.
        functions = []
        visited = set()

        def add_function(function):
            if function in visited:
                return

            visited.add(function)

            for input_tensor in function.inputs:
                if input_tensor.creator is not None:
                    add_function(input_tensor.creator)

            functions.append(function)

        add_function(self.creator)

        # Traverse the graph in reverse order.
        for function in reversed(functions):

            # Retrieve the output tensor.
            output = function.outputs[0]()

            if output is None:
                raise RuntimeError(
                    "An operation output was released from memory."
                )

            # Calculate gradients for the operation inputs.
            input_grads = function.backward(output.grad)

            # Normalize the result to a tuple.
            if not isinstance(input_grads, tuple):
                input_grads = (input_grads,)

            # Accumulate gradients in each input tensor.
            for input_tensor, input_grad in zip(
                function.inputs, input_grads
            ):

                if not input_tensor.requires_grad:
                    continue

                input_grad = np.asarray(input_grad)

                if input_tensor.grad is None:
                    input_tensor.grad = input_grad
                else:
                    input_tensor.grad = (
                        input_tensor.grad + input_grad
                    )
                    
    def __mul__(self, other):
     from mininn.function import Mul

     if not isinstance(other, Tensor):
        other = Tensor(other)

     return Mul()(self, other)
    
    def __rmul__(self, other):
     return self * other