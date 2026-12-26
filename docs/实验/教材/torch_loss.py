"""使用 PyTorch 复核 0.8 的手算结果。"""
import torch
from torch.nn.functional import cross_entropy

z = torch.log(torch.tensor([[0.4, 0.3, 0.2, 0.1]])).requires_grad_()
loss = cross_entropy(z, torch.tensor([0]))
loss.backward()
print(round(loss.item(), 4), [round(g, 3) for g in z.grad[0].tolist()])
assert torch.allclose(z.grad, torch.tensor([[-0.6, 0.3, 0.2, 0.1]]))
