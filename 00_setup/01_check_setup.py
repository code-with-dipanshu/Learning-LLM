import sys
import torch

print("Python version :", sys.version.split()[0])
print("Python location:", sys.executable)
print("PyTorch version:", torch.__version__)

gpu_ready = torch.cuda.is_available()
print("GPU ready?     :", gpu_ready)

if gpu_ready:
    device = "cuda"
    gpu = torch.cuda.get_device_properties(0)
    print("GPU name       :", gpu.name)
    print("GPU memory (GB):", round(gpu.total_memory / 1024**3, 1))
else:
    device = "cpu"

numbers = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device)
doubled = numbers * 2

print("numbers:", numbers)
print("doubled:", doubled)
print("shape  :", doubled.shape)
print("device :", doubled.device)