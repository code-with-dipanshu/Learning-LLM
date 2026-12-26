import torch

a = [1, 2, 3]
b = [4, 5, 6]

total = 0
for i in range(3):
    total += a[i] * b[i]
    print(a[i], "x", b[i], "-> total is now", total)


A = [[1, 2, 3], [4, 5, 6]]
B = [[1, 0], [0, 1], [1, 1]]
result = [[0, 0], [0, 0]]

print(result)

for row in range(2):
    for col in range(2):
        for k in range(3):
            result[row][col] += A[row][k] * B[k][col]

print("by hand   :", result)\

A_t = torch.tensor(A)
B_t = torch.tensor(B)
C = A_t @ B_t

print("PyTorch   :", C)
print("shape     :", C.shape)
print("same?     :", torch.equal(C, torch.tensor(result)))