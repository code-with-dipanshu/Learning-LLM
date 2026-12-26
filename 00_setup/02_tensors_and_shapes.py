import torch as th

ids = th.tensor([5,8,2])
vec = th.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])

print("ids shape    :", ids.shape)
print("ids dtype    :", ids.dtype)
print("vectors shape:", vec.shape)
print("vectors dtype:", vec.dtype)


print("row 0        :", vec[0])
print("row 2, col 1 :", vec[2, 1])
print("all of col 1 :", vec[:, 1])

six = th.arange(6)
print("six          :", six)
print("as 2 x 3     :", six.reshape(2, 3))
print("as 3 x 2     :", six.reshape(3, 2))

