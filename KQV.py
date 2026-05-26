import torch
import torch.nn.functional as f 

# dummy values 3 tokens 4 d embeddings 
seq_len = 3
dim_k = 4

Q = torch.rand(seq_len, dim_k) # (3,4)
K = torch.rand(seq_len, dim_k)
V = torch.rand(seq_len, dim_k)

# value for q normal one wou8ld have the weights w_q (x) in relation to the learned weights we just skip it here for this dummy implemnetation

# scores how much each token attens to each other token isnt that Q and K
scores = Q @ K.T #(3,3)
# scale so large values don't kill softmax gradients 
scores = scores / dim_k ** 0.5
# softmax so each row sums to 1 
weights = f.softmax(scores, dim=1) # 3,3

output = weights @ V # 3,4

# Verify weights sum to 1
print(weights.sum(dim=-1))    # should print tensor([1., 1., 1.])
print(output)