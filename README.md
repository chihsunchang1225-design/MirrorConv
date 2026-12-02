# MirrorConv: Parameter-Shared Staggered Topology Operator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

English | [繁體中文](README_cn.md)

This is the official PyTorch implementation of **MirrorConv**, a lightweight convolutional operator designed for Extreme Lightweight Vision Models.

### Installation

For the fastest setup, you can install MirrorConv directly from GitHub using `pip`. Choose one of the methods below:

**Method 1: Using git (Recommended)**
```bash
pip install git+https://github.com/chihsunchang1225-design/MirrorConv.git
```

**Method 2: Direct download (If you don't have git installed)**
```bash
pip install https://github.com/chihsunchang1225-design/MirrorConv/archive/refs/heads/main.zip
```

*(Note: We recommend installing it within a virtual environment.)*

## 💻 Quick Start

MirrorConv provides several variants of the Parameter-Shared Staggered Topology Operator. You can easily integrate them into any existing PyTorch model as a drop-in replacement for standard spatial convolutions.

### Basic Usage (Primary Recommended)
The paper primarily recommends **`MirrorConv_Twin`** for extreme lightweight vision models. The API design closely follows `torch.nn.Conv2d`.

```python
import torch
from MirrorConv import MirrorConv_Twin

# 1. Initialize the operator
layer = MirrorConv_Twin(
    in_channels=32, 
    out_channels=64, 
    kernel_size=3, 
)

# 2. Create dummy input tensor (Batch, Channels, Height, Width)
x = torch.randn(1, 32, 224, 224)

# 3. Forward pass
output = layer(x)

print(f"Input shape:  {x.shape}")
print(f"Output shape: {output.shape}")
# Expected Output: torch.Size([1, 64, 224, 224])
```

---

## 📚 Detailed API Reference & Usage Guide

Depending on your experimental needs, MirrorConv exposes multiple modules ranging from highly optimized wrappers to independent building blocks.

### 1. Primary Recommended Variants (No Dynamic Rectifier)
**🟢 Highly recommended for edge devices.** These are the most efficient variants and the final recommended configurations based on our empirical studies.

- `MirrorConv_Twin`: Primary recommended operator (Twin mode).
- `MirrorConv_Chain`: Secondary recommended operator (Chain mode).
- `MirrorConv_Random`: General lightweight baseline (Random mode).

**Usage Example:**
```python
from MirrorConv import MirrorConv_Twin

# The API signature is identical for Twin, Chain, and Random modes (No Rectifier)
layer = MirrorConv_Twin(
    in_channels=32,             # [Required] Number of input channels (int)
    out_channels=64,            # [Required] Number of output channels (int)
    kernel_size=3,              # [Optional] Default: 3
    stride=1,                   # [Optional] Default: 1
    padding=None,               # [Optional] Default: None (Auto-calculated to preserve spatial dimensions)
    dilation=1,                 # [Optional] Default: 1
    bias=False                  # [Optional] Default: False
)
```

### 2. Exploratory & Ablation Variants (With Dynamic Rectifier)
**🟠 For researchers interested in boundary exploration.** These variants include the Dynamic Rectification block. Extensive experiments demonstrate they do not always provide the optimal efficiency-accuracy trade-off, but they are useful for ablation studies.

- `MirrorConv_Twin_Rectifier`
- `MirrorConv_Chain_Rectifier`
- `MirrorConv_Random_Rectifier`

**Usage Example:**
```python
from MirrorConv import MirrorConv_Twin_Rectifier

# These variants include the additional 'rectifier_kernel_size' parameter
layer_with_rectifier = MirrorConv_Twin_Rectifier(
    in_channels=32,             # [Required] Number of input channels
    out_channels=64,            # [Required] Number of output channels
    kernel_size=3,              # [Optional] Main spatial kernel size. Default: 3
    stride=1,                   # [Optional] Default: 1
    padding=None,               # [Optional] Default: None
    dilation=1,                 # [Optional] Default: 1
    bias=False,                 # [Optional] Default: False
    rectifier_kernel_size=3     # [Optional] Kernel size for the dynamic rectifier. 
                                # If None, defaults to kernel_size.
)
```

### 3. Core Base Operator
If you want complete parametric control over the architectural behavior, you can call the base class directly.

```python
from MirrorConv import Base_MirrorConv

base_layer = Base_MirrorConv(
    in_channels=32,
    out_channels=64,
    kernel_size=3,
    
    # --- Base_MirrorConv Exclusive Architectural Controls ---
    mode='standard',            # Mode string. Default: 'standard'
                                # Options: 'standard', 'full_random', 'standard_no_Rectifier', 'full_random_no_Rectifier'
    twin_mode=True              # Channel parity logic. Default: True
                                # True: Twin mode logic / False: Chain mode logic
)
```

### 4. Internal Sub-Modules (For Customization)
To facilitate deep ablation studies and custom architectural designs, we explicitly expose the underlying building blocks.

**Block A: MirrorFusion (Feature Fusion and Symmetry Generation)**
```python
from MirrorConv import MirrorFusion

fusion_block = MirrorFusion(
    in_channels=32,             # [Required]
    half_channels=16,           # [Required] Usually half of out_channels
    aligned_out=32,             # [Required] Usually half_channels * 2
    is_random=False             # [Required] False (Mirror mode) or True (Random mode)
)
fused_features = fusion_block(torch.randn(1, 32, 224, 224))
```

**Block B: Dynamic_Rectifier (Dynamic Rectification)**
```python
from MirrorConv import Dynamic_Rectifier

rectifier_block = Dynamic_Rectifier(
    aligned_out=32,             # [Required] Channels aligned from the Fusion block
    rectifier_kernel_size=3,    # [Required] Spatial kernel size for the rectifier
    padding=1                   # [Required] Usually rectifier_kernel_size // 2
)
# Recommended input: features already processed by Fusion.
adjusted_features = rectifier_block(fused_features)
```

## 📖 Citation

If you find MirrorConv useful in your research, we kindly request that you cite our primary journal paper (currently under review). If you are specifically referencing our published conference findings, please cite the IEEE ARIS 2026 paper.

**[Primary Citation] Journal Paper (Under Review):**
> The core architecture and comprehensive experiments have been submitted to a journal. Citation details will be updated here upon official acceptance.

**[Secondary] Published Conference Paper (IEEE ARIS 2026):**
```bibtex
@inproceedings{shih2026mirrorconv,
  title={MirrorConv: A Parameter-Shared Staggered Topology Operator for Extreme Lightweight Vision Models and its Empirical Robustness Analysis},
  author={Shih, Jia-Shing and Chang, Chi-Hsun},
  booktitle={2026 International Conference on Advanced Robotics and Intelligent Systems (ARIS)},
  year={2026},
  month={Aug.},
  address={Tainan, Taiwan},
  publisher={IEEE}
}
```