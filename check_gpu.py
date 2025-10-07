import torch

if torch.cuda.is_available():
    print("✅ Success! CUDA is available.")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("❌ Failure. CUDA is not available to PyTorch.")