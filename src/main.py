import torch

x = torch.tensor(3.0, requires_grad=True)
y = torch.tensor(2.0, requires_grad=True)
for i in range(4):
    x.grad = None
    y.grad = None

    z = 3*x**3 - 5*y**2
    print(z)
    z.backward()
    print(x.grad)
    print(y.grad)