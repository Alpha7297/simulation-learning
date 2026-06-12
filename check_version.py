import sys
import taichi as ti
import numpy as np
ti.init(arch=ti.cpu)
REQUIRED_PYTHON = (3, 11, 15)
REQUIRED_TAICHI = (1,7,4)
REQUIRED_NUMPY = "2.3.1"

if sys.version_info[:3] != REQUIRED_PYTHON:
    raise AssertionError(
        f"Python 版本必须为 {REQUIRED_PYTHON[0]}.{REQUIRED_PYTHON[1]}.{REQUIRED_PYTHON[2]}，"
        f"当前版本为 {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )

if ti.__version__ != REQUIRED_TAICHI:
    raise AssertionError(
        f"Taichi 版本必须为 {REQUIRED_TAICHI}，当前版本为 {ti.__version__}"
    )

print("所有依赖版本均符合要求！")