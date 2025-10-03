import torch, platform, os
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version seen by torch:", torch.version.cuda)
print("CuDNN:", torch.backends.cudnn.version(), "enabled:", torch.backends.cudnn.enabled)
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    print("Device count:", torch.cuda.device_count())
else:
    print("WHY no CUDA? maybe wrong wheel/driver. See steps below.")
