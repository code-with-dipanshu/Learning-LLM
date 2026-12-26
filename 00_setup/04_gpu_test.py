import time
import torch

x = torch.tensor([1.0, 2.0, 3.0])
x_gpu = x.to("cuda")
print("x is on     :", x.device)
print("x_gpu is on :", x_gpu.device)


size = 4000
a = torch.rand(size, size)
b = torch.rand(size, size)

start = time.perf_counter()
c = a @ b
cpu_time = time.perf_counter() - start
print("CPU seconds :", round(cpu_time, 4))


a_gpu = a.to("cuda")
b_gpu = b.to("cuda")
a_gpu @ b_gpu                # warm-up: the first run is slower
torch.cuda.synchronize()

start = time.perf_counter()
c_gpu = a_gpu @ b_gpu
torch.cuda.synchronize()
gpu_time = time.perf_counter() - start
print("GPU seconds :", round(gpu_time, 4))
print("GPU is", round(cpu_time / gpu_time, 1), "times faster")

one_table = size * size * 4 / 1024**2
print("one table MB:", round(one_table, 1))
print("GPU used MB :", round(torch.cuda.memory_allocated() / 1024**2, 1))

