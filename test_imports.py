import sys

def check_imports():
    print("Checking core dependencies...\n")
    
    try:
        import cv2
        print(f"[OK] OpenCV successfully imported (Version: {cv2.__version__})")
    except ImportError as e:
        print(f"[ERROR] Failed to import OpenCV: {e}")

    try:
        import torch
        print(f"[OK] PyTorch successfully imported (Version: {torch.__version__}, CUDA Available: {torch.cuda.is_available()})")
    except ImportError as e:
        print(f"[ERROR] Failed to import PyTorch: {e}")

    try:
        import ultralytics
        from ultralytics import YOLO
        print(f"[OK] Ultralytics successfully imported (Version: {ultralytics.__version__})")
    except ImportError as e:
        print(f"[ERROR] Failed to import Ultralytics: {e}")

    try:
        import numpy as np
        print(f"[OK] Numpy successfully imported (Version: {np.__version__})")
    except ImportError as e:
        print(f"[ERROR] Failed to import Numpy: {e}")

    try:
        import roboflow
        print(f"[OK] Roboflow successfully imported (Version: {roboflow.__version__})")
    except ImportError as e:
        print(f"[ERROR] Failed to import Roboflow: {e}")

if __name__ == "__main__":
    check_imports()
    print("\nEnvironment check complete!")
