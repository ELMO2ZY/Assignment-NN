import torch

input_size = 3
hidden_size = 4
output_size = 2
x = torch.tensor([0.2, -0.1, 0.5], dtype=torch.float32)
W1 = torch.empty(hidden_size, input_size).uniform_(-0.5, 0.5)
W2 = torch.empty(output_size, hidden_size).uniform_(-0.5, 0.5)
b1 = torch.full((hidden_size,), 0.5)
b2 = torch.full((output_size,), 0.7)
hidden = torch.tanh(W1 @ x + b1)
output = torch.tanh(W2 @ hidden + b2)
print("Network output:")
print(output)