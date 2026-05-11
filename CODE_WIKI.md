# GIFNet Code Wiki

> **论文**: *One Model for ALL: Low-Level Task Interaction Is a Key to Task-Agnostic Image Fusion* (CVPR 2025)
>
> **核心思想**: 通过低层任务交互(Low-Level Task Interaction)实现任务无关(Task-Agnostic)的图像融合，一个模型即可处理多种图像融合任务。

---

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 项目架构总览](#2-项目架构总览)
- [3. 目录结构](#3-目录结构)
- [4. 技术栈与依赖](#4-技术栈与依赖)
- [5. 核心模型架构](#5-核心模型架构)
  - [5.1 整体网络结构](#51-整体网络结构)
  - [5.2 共享特征提取器 (SharedFeatureExtractor)](#52-共享特征提取器-sharedfeatureextractor)
  - [5.3 任务特定特征提取器 (TransformerSpecificExtractor)](#53-任务特定特征提取器-transformerspecificextractor)
  - [5.4 互补特征融合模块 (ComplementFeatureFusionModule)](#54-互补特征融合模块-complementfeaturefusionmodule)
  - [5.5 CNN 特定解码器 (CNNspecificDecoder)](#55-cnn-特定解码器-cnnspecificdecoder)
  - [5.6 重建解码器 (ReconstructionDecoder)](#56-重建解码器-reconstructiondecoder)
  - [5.7 主模型 (TwoBranchesFusionNet)](#57-主模型-twobranchesfusionnet)
- [6. Swin Transformer 组件详解](#6-swin-transformer-组件详解)
  - [6.1 修正层归一化 (RLN)](#61-修正层归一化-rln)
  - [6.2 窗口注意力 (WindowAttention)](#62-窗口注意力-windowattention)
  - [6.3 注意力模块 (Attention)](#63-注意力模块-attention)
  - [6.4 Transformer 块 (TransformerBlock)](#64-transformer-块-transformerblock)
  - [6.5 基础层 (BasicLayer)](#65-基础层-basiclayer)
  - [6.6 Patch 嵌入与反嵌入](#66-patch-嵌入与反嵌入)
  - [6.7 Transformer 网络 (TransformerNet)](#67-transformer-网络-transformernet)
- [7. 训练流程](#7-训练流程)
  - [7.1 协作训练策略](#71-协作训练策略)
  - [7.2 损失函数](#72-损失函数)
  - [7.3 训练参数](#73-训练参数)
- [8. 推理流程](#8-推理流程)
  - [8.1 灰度图像融合](#81-灰度图像融合)
  - [8.2 彩色图像融合 (YCbCr)](#82-彩色图像融合-ycbcr)
  - [8.3 遥感图像融合](#83-遥感图像融合)
- [9. 数据集模块](#9-数据集模块)
- [10. 工具函数](#10-工具函数)
- [11. SSIM/MS-SSIM 模块](#11-ssimmsssim-模块)
- [12. 模块依赖关系图](#12-模块依赖关系图)
- [13. 数据流图](#13-数据流图)
- [14. 运行指南](#14-运行指南)
  - [14.1 环境配置](#141-环境配置)
  - [14.2 测试运行](#142-测试运行)
  - [14.3 训练运行](#143-训练运行)

---

## 1. 项目概述

GIFNet 是一个**任务无关的图像融合框架**，旨在用**单一模型**处理多种图像融合任务。该项目支持以下六种融合任务：

| 任务 | 缩写 | 输入模态 | 说明 |
|------|------|----------|------|
| 红外与可见光图像融合 | IVIF | 红外 + 可见光 | 热信息与纹理细节融合 |
| 多聚焦图像融合 | MFIF | 近焦 + 远焦 | 不同聚焦区域融合 |
| 多曝光图像融合 | MEIF | 过曝 + 欠曝 | 不同曝光图像融合 |
| 医学图像融合 | Medical | MRI + PET | 解剖与功能信息融合 |
| 近红外与可见光融合 | NIR-VIS | 近红外 + 可见光 | NIR 信息与可见光融合 |
| 遥感图像融合 | Remote | 多光谱 + 全色 | 空间与光谱信息融合 |

**核心创新点**:
- **协作训练 (Collaborative Training)**: 不同融合任务之间共享特征并交互，实现跨任务协同增益
- **桥接域间隙 (Bridging the Domain Gap)**: 引入重建任务和增强的 RGB 联合数据集，改善特征对齐
- **通用性 (Versatility)**: 单一模型、单一检查点处理所有融合任务，无需任务特定适配
- **单模态增强 (Single-Modality Enhancement)**: 将图像融合与单模态增强集成

---

## 2. 项目架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                         GIFNet 系统架构                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入图像 (IR/Vis)                                                  │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────────────────┐                                        │
│  │  SharedFeatureExtractor │  ← 共享CNN特征提取 (Dense连接)          │
│  │  (conv_1→conv_2→conv_3) │                                        │
│  └───────────┬─────────────┘                                        │
│              │ fea_com (共享特征)                                     │
│              ├──────────────────────┐                                │
│              ▼                      ▼                                │
│  ┌──────────────────┐  ┌──────────────────────┐                     │
│  │ ReconstructionDec │  │ TransformerSpecific  │                     │
│  │ (重建解码器)       │  │ Extractor (SwinTF)   │                     │
│  │ → out_rec         │  │ IVIF分支 ↔ MFIF分支   │                     │
│  └──────────────────┘  │ → fea_fused           │                     │
│                        └──────────┬───────────┘                     │
│                                   │                                  │
│                                   ▼                                  │
│                        ┌──────────────────────┐                     │
│                        │ ComplementFeature    │                      │
│                        │ FusionModule         │                      │
│                        │ (通道注意力融合)       │                      │
│                        └──────────┬───────────┘                     │
│                                   │                                  │
│                                   ▼                                  │
│                        ┌──────────────────────┐                     │
│                        │ CNNspecificDecoder   │                      │
│                        │ (CNN解码器)           │                      │
│                        │ → out_f (融合结果)     │                      │
│                        └──────────────────────┘                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. 目录结构

```
GIFNet/
├── GIFNet_model.py              # 核心模型定义（所有网络层与模块）
├── train.py                     # 训练入口脚本
├── test.py                      # 测试/推理入口脚本
├── args.py                      # 超参数与配置定义
├── utils.py                     # 通用工具函数
├── GIFNetDataset.py             # 训练数据集加载器
├── FuseDataset.py               # 测试数据集加载器（多任务）
├── testMat.py                   # 损失曲线可视化工具
├── Matlab_SeparateChannelsIntoFused.m  # 遥感融合后处理（Matlab）
├── requirements.txt             # Python 依赖列表
├── README.md                    # 项目说明文档
├── pytorch_msssim/              # MS-SSIM 损失函数实现
│   └── __init__.py
├── model/                       # 预训练模型权重
│   └── Final.model
├── images/                      # 示例测试图像
│   ├── IVIF/                    # 红外-可见光融合样本
│   ├── MFIF/                    # 多聚焦融合样本
│   ├── MEIF/                    # 多曝光融合样本
│   ├── Medical/                 # 医学图像融合样本
│   ├── NIR-VIS/                 # 近红外-可见光融合样本
│   └── Remote/                  # 遥感图像融合样本
├── outputs/                     # 推理输出目录
├── train_data/                  # 训练数据目录（需手动下载）
└── train_checkpoints/           # 历史检查点链接
```

---

## 4. 技术栈与依赖

### 核心框架

| 库 | 版本 | 用途 |
|----|------|------|
| PyTorch | 1.8.0+cu111 | 深度学习框架 |
| torchvision | 0.9.0+cu111 | 视觉模型与变换 |
| CUDA | 12.1 | GPU 加速 |

### 关键依赖

| 库 | 版本 | 用途 |
|----|------|------|
| timm | 1.0.14 | Swin Transformer 组件 (`to_2tuple`, `trunc_normal_`) |
| einops | 0.8.0 | 张量操作 |
| opencv-python | 4.8.1.78 | 图像读写与处理 |
| numpy | 1.23.5 | 数值计算 |
| scipy | 1.10.1 | .mat 文件读写 |
| pillow | 10.4.0 | 图像加载 |
| matplotlib | 3.7.2 | 可视化 |
| seaborn | 0.13.2 | 热力图可视化 |
| scikit-image | 0.21.0 | 图像处理指标 |
| pytorch-lightning | 1.4.4 | 训练框架（已引入但未深度使用） |
| thop | 0.1.1 | 模型参数量计算 |
| h5py | 3.11.0 | HDF5 数据格式支持 |

### 运行环境

- Python 3.8.17
- CUDA 11.1+
- GPU 推荐（`args.cuda = 1`）

---

## 5. 核心模型架构

### 5.1 整体网络结构

主模型 `TwoBranchesFusionNet` 由四个核心子模块组成：

```
TwoBranchesFusionNet
├── getSharedFeatures    → SharedFeatureExtractor   (共享特征提取)
├── extractor_multask    → TransformerSpecificExtractor (任务特定特征提取)
├── cnnDecoder           → CNNspecificDecoder        (融合解码器)
└── decoder_rec          → ReconstructionDecoder     (重建解码器)
```

### 5.2 共享特征提取器 (SharedFeatureExtractor)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `SharedFeatureExtractor` 类

采用**密集连接 (Dense Connection)** 的 CNN 结构，逐步提取并累积共享特征：

```
输入: x (双模态拼接, channel*2 通道)
  │
  ├── conv_1: ConvLayer(channel*2 → 32)     → x_1
  ├── conv_2: ConvLayer(32+2 → 32)          → x_2  (输入: x ⊕ x_1)
  └── conv_3: ConvLayer(32+32+2 → 32)       → x_3  (输入: x ⊕ x_1 ⊕ x_2)
  │
  输出: cat(x, x_1, x_2, x_3) → (32+32+32+2) 通道
```

**关键设计**:
- 每层卷积后使用 `ReflectionPad2d` 避免边界伪影
- 密集跳跃连接保留不同层级的特征信息
- 输出通道数 `32+32+32+2 = 98`，其中 `+2` 来自原始输入的通道维度

### 5.3 任务特定特征提取器 (TransformerSpecificExtractor)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `TransformerSpecificExtractor` 类

基于 **Swin Transformer** 的双分支交互模块，是 GIFNet 的核心创新：

```
输入: fea_com_ivif (IVIF共享特征), fea_com_mfif (MFIF共享特征)
  │
  └── SwinTransformerSpecific (TransformerNet)
      ├── patch_embed_ivif  (PatchEmbed: 1x1 patch, 3x3 conv)
      ├── patch_embed_mfif  (PatchEmbed: 1x1 patch, 3x3 conv)
      ├── layer1 (BasicLayer)
      │   └── TransformerBlock × depth
      │       ├── RLN (修正层归一化)
      │       ├── Attention (窗口注意力 + DWConv)
      │       │   ├── IVIF分支: Q,K,V 计算
      │       │   ├── MFIF分支: Q_mfif, K_mfif, V_mfif 计算
      │       │   └── 跨任务注意力交互
      │       └── Mlp (前馈网络)
      └── patch_unembed (PatchUnEmbed: PixelShuffle)
  │
  输出: fea_fused (任务特定融合特征)
```

**跨任务交互机制**:
- `trainingTag=1` (IVIF 训练): IVIF 分支梯度正常传播，MFIF 分支 `torch.no_grad()` 冻结
- `trainingTag=2` (MFIF 训练): MFIF 分支梯度正常传播，IVIF 分支 `torch.no_grad()` 冻结
- 在 `BasicLayer` 中，偶数层通过可学习权重 `weights[i]` 进行跨任务特征混合

### 5.4 互补特征融合模块 (ComplementFeatureFusionModule)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `ComplementFeatureFusionModule` 类

基于**通道注意力**的特征融合，将共享特征与任务特定特征进行融合：

```
输入: [fea_com, fea_fused]
  │
  ├── concat(fea_com, fea_fused) → (98×2) 通道
  ├── MLP:
  │   ├── Conv2d(196 → 98, 1x1)
  │   ├── ReLU
  │   └── Conv2d(98 → embed_size*2, 1x1)
  │
  输出: attn (通道注意力权重)
```

### 5.5 CNN 特定解码器 (CNNspecificDecoder)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `CNNspecificDecoder` 类

将融合后的特征解码为最终融合图像：

```
输入: [fea_com, fea_fused]
  │
  ├── ComplementFeatureFusionModule → attn
  ├── Decoder (4层):
  │   ├── ReflectionPad2d(1) + Conv2d(128→64) + ReLU
  │   ├── ReflectionPad2d(1) + Conv2d(64→32)  + ReLU
  │   ├── ReflectionPad2d(1) + Conv2d(32→16)  + ReLU
  │   └── ReflectionPad2d(1) + Conv2d(16→1)   + Tanh
  │
  输出: x / 2 + 0.5 (归一化到 [0, 1])
```

### 5.6 重建解码器 (ReconstructionDecoder)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `ReconstructionDecoder` 类

辅助重建解码器，用于**重建任务**（辅助训练），强制共享特征保留源图像信息：

```
输入: fea_com (98 通道)
  │
  ├── Decoder (4层):
  │   ├── ReflectionPad2d(1) + Conv2d(98→64)  + ReLU
  │   ├── ReflectionPad2d(1) + Conv2d(64→32)  + ReLU
  │   ├── ReflectionPad2d(1) + Conv2d(32→16)  + ReLU
  │   └── ReflectionPad2d(1) + Conv2d(16→1)   + Tanh
  │
  输出: out_rec (重建图像)
```

### 5.7 主模型 (TwoBranchesFusionNet)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `TwoBranchesFusionNet` 类

整合所有子模块的主模型类，提供四个前向传播接口：

| 方法 | 功能 | 用途 |
|------|------|------|
| `forward_encoder(x, y)` | 拼接双模态输入 → 共享特征提取 | 编码器 |
| `forward_MultiTask_branch(fea_com_ivif, fea_com_mfif, trainingTag)` | 双分支 Swin Transformer 交互 | 任务特定提取 |
| `forward_mixed_decoder(fea_com, fea_fused)` | 互补特征融合 + CNN 解码 | 融合解码 |
| `forward_rec_decoder(fea_com)` | 重建解码 | 辅助训练 |
| `forward(x, y)` | 完整推理流程（默认 trainingTag=2） | 推理 |

---

## 6. Swin Transformer 组件详解

### 6.1 修正层归一化 (RLN)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `RLN` 类

在标准 LayerNorm 基础上增加了**元学习缩放**机制：

```python
class RLN(nn.Module):
    # 参数:
    #   weight: (1, dim, 1, 1)  可学习缩放
    #   bias:   (1, dim, 1, 1)  可学习偏移
    #   meta1:  Conv2d(1→dim)   基于std的缩放
    #   meta2:  Conv2d(1→dim)   基于mean的偏移
    #
    # 输出: (normalized, rescale, rebias)
    #   rescale = meta1(std)    用于后续特征重缩放
    #   rebias  = meta2(mean)   用于后续特征重偏移
```

**设计意图**: 通过 `rescale` 和 `rebias` 在 Transformer 块的残差连接中进行特征重校准，增强模型对不同输入分布的适应性。

### 6.2 窗口注意力 (WindowAttention)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `WindowAttention` 类

Swin Transformer 风格的窗口注意力，支持**跨任务注意力交互**：

**核心参数**:
- `dim`: 特征维度
- `window_size`: 窗口大小 (默认 8)
- `num_heads`: 注意力头数
- `shift_size`: 移位窗口偏移量

**跨任务交互逻辑**:

| trainingTag | 主任务 | 辅助任务 | 注意力计算 |
|-------------|--------|----------|-----------|
| 1 (IVIF) | IVIF | MFIF | IVIF: Q×K→attn→attn@V; MFIF: shift=0时Q×K_mfif, shift>0时Q_mfif×K_mfif |
| 2 (MFIF) | MFIF | IVIF | MFIF: Q_mfif×K_mfif; IVIF: shift=0时Q_mfif×K, shift>0时Q×K |

**关键设计**: 辅助任务分支始终在 `torch.no_grad()` 下计算，仅主任务分支参与梯度更新。移位窗口 (shift_size > 0) 和非移位窗口交替使用，实现跨窗口信息交互。

### 6.3 注意力模块 (Attention)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `Attention` 类

集成了**深度可分离卷积 (DWConv)** 和**窗口注意力**的混合注意力模块：

**子模块**:
| 组件 | 说明 |
|------|------|
| `V` / `V_mfif` | Value 投影 (Conv2d 1×1) |
| `QK` / `QK_mfif` | Query-Key 联合投影 (Conv2d 1×1, 输出 2×dim) |
| `conv` / `conv_mfif` | DWConv 局部特征提取 (5×5, groups=dim) |
| `proj` / `proj_mfif` | 输出投影 (Conv2d 1×1) |
| `attn` | WindowAttention 窗口注意力 |

**前向流程**:
```
输入: x_ivif, x_mfif
  │
  ├── V = self.V(x_ivif)            [no_grad for MFIF]
  ├── QK = self.QK(x_ivif)          [no_grad for MFIF]
  ├── QKV = cat(QK, V)
  ├── 窗口分区 (window_partition)
  ├── WindowAttention (跨任务交互)
  ├── 窗口合并 (window_reverse)
  ├── 反向循环移位
  ├── DWConv 局部特征
  └── proj(conv_out + attn_out)      [no_grad for MFIF]
```

### 6.4 Transformer 块 (TransformerBlock)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `TransformerBlock` 类

标准 Transformer 块，包含注意力层和 MLP 层，支持双分支处理：

```
输入: x_ivif, x_mfif, trainingTag
  │
  ├── RLN 归一化 → (x, rescale, rebias)
  ├── Attention(x_ivif, x_mfif, trainingTag)
  ├── 重缩放: x = x * rescale + rebias
  ├── 残差连接: x = identity + x
  │
  ├── RLN 归一化 (mlp_norm)
  ├── Mlp(x_ivif) / Mlp_mfif(x_mfif)
  ├── 重缩放: x = x * rescale + rebias
  └── 残差连接: x = identity + x
```

**注意**: IVIF 和 MFIF 分支使用**独立的** MLP 层 (`self.mlp` / `self.mlp_mfif`) 和归一化层 (`self.norm1` / `self.norm1_mfif`)。

### 6.5 基础层 (BasicLayer)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `BasicLayer` 类

包含多个 TransformerBlock 的层，实现**跨任务特征混合**：

**关键参数**:
- `attn_ratio`: 使用注意力的块比例 (默认 1.0，即全部使用)
- `attn_loc`: 注意力块位置 ('last' / 'first' / 'middle')
- `weights` / `weights_mfif`: 可学习的跨任务混合权重

**跨任务特征混合**:
```python
# IVIF 训练时 (trainingTag=1):
for i, blk in enumerate(self.blocks):
    x_ivif, x_mfif = blk(x_ivif, x_mfif, trainingTag)
    if i % 2 == 0:
        x_ivif = x_ivif + weights[i] * x_mfif  # MFIF信息注入IVIF

# MFIF 训练时 (trainingTag=2):
for i, blk in enumerate(self.blocks):
    x_ivif, x_mfif = blk(x_ivif, x_mfif, trainingTag)
    if i % 2 == 0:
        x_mfif = x_mfif + weights_mfif[i] * x_ivif  # IVIF信息注入MFIF
```

### 6.6 Patch 嵌入与反嵌入

**PatchEmbed** — 将输入图像映射到嵌入空间：
- `patch_size=1`, `kernel_size=3` → 3×3 卷积，步长 1
- 输入: `(B, in_chans, H, W)` → 输出: `(B, embed_dim, H, W)`

**PatchUnEmbed** — 将嵌入特征还原为图像空间：
- 使用 `PixelShuffle` 进行上采样
- `patch_size=1`, `kernel_size=3` → 3×3 卷积 + PixelShuffle
- 输入: `(B, embed_dim, H, W)` → 输出: `(B, out_chans, H, W)`

### 6.7 Transformer 网络 (TransformerNet)

**文件**: [GIFNet_model.py](GIFNet_model.py) — `TransformerNet` 类

Swin Transformer 主网络，配置如下：

| 参数 | 值 | 说明 |
|------|-----|------|
| `embed_dims` | [98, 48] | 嵌入维度 |
| `depths` | [2] | 每层 Transformer 块数 |
| `num_heads` | [2] | 注意力头数 |
| `attn_ratio` | [1] | 全部使用注意力 |
| `conv_type` | ['DWConv'] | 深度可分离卷积 |
| `mlp_ratios` | [2.0] | MLP 隐藏层比例 |
| `window_size` | 8 | 窗口大小 |

**前向流程**:
```
x_ivif → check_image_size → patch_embed_ivif ─┐
                                                ├→ layer1 → patch_unembed → 裁剪padding
x_mfif → check_image_size → patch_embed_mfif ─┘
```

---

## 7. 训练流程

### 7.1 协作训练策略

**文件**: [train.py](train.py)

训练采用**双分支交替训练**策略，每个 batch 同时训练 IVIF 和 MFIF 两个任务：

```
每个 Batch:
  │
  ├── IVIF 分支 (trainingTag=1):
  │   ├── fea_com = encoder(ir, vis)              [梯度传播]
  │   ├── fea_com_mfif = encoder(NF, FF)          [no_grad]
  │   ├── out_rec = rec_decoder(fea_com)          [梯度传播]
  │   ├── fea_fused = multiTask(fea_com, fea_com_mfif, tag=1)  [梯度传播]
  │   ├── out_f = mixed_decoder(fea_com, fea_fused)            [梯度传播]
  │   └── 计算 IVIF 损失并反向传播
  │
  └── MFIF 分支 (trainingTag=2):
      ├── fea_com = encoder(NF, FF)               [梯度传播]
      ├── fea_com_ivif = encoder(ir, vis)          [no_grad]
      ├── out_rec = rec_decoder(fea_com)           [梯度传播]
      ├── fea_fused = multiTask(fea_com_ivif, fea_com, tag=2)  [梯度传播]
      ├── out_f = mixed_decoder(fea_com, fea_fused)            [梯度传播]
      └── 计算 MFIF 损失并反向传播
```

### 7.2 损失函数

#### IVIF 分支损失

| 损失项 | 公式 | 说明 |
|--------|------|------|
| CNN 特征加权 MSE | `w_ir * MSE(out_f, ir) + w_vi * MSE(out_f, vi)` | 基于 DenseNet 梯度特征的加权融合损失 |
| 重建损失 | `1 - SSIM(out_rec, vi) + MSE(out_rec, vi)` | 辅助重建任务损失 |
| **总损失** | `item1_IM_loss_cnn + item1_commonLoss` | 融合损失 + 重建损失 |

**CNN 特征权重计算**:
1. 使用 DenseNet-121 提取 5 层特征
2. 对每层特征计算梯度平方和
3. 通过 softmax 生成权重:
   - `w_ir = exp(grad_ir) / (exp(grad_ir) + exp(grad_vi))`
   - `w_vi = exp(grad_vi) / (exp(grad_ir) + exp(grad_vi))`

#### MFIF 分支损失

| 损失项 | 公式 | 说明 |
|--------|------|------|
| 监督损失 | `MSE(out_f, vi)` | 与可见光图像的 MSE |
| 重建损失 | `1 - SSIM(out_rec, vi) + MSE(out_rec, vi)` | 辅助重建任务损失 |
| **总损失** | `item2_supLoss + item2_commonLoss` | 监督损失 + 重建损失 |

### 7.3 训练参数

**文件**: [args.py](args.py)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lr` | 1e-3 | 学习率 |
| `epochs` | 2 | 训练轮数 |
| `batch_size` | 8 | 批大小 |
| `n` | 64 | 滤波器数量 |
| `channel` | 1 | 输入通道数 (1=灰度, 3=RGB) |
| `s` | 3 | 卷积核大小 |
| `stride` | 1 | 卷积步长 |
| `num_block` | 4 | 网络块数 |
| `train_num` | 20000 | 训练图像数量 |
| `cuda` | 1 | 是否使用 CUDA |
| `device` | 0 | GPU 设备号 |
| `Height/Width` | 128 | 输入图像尺寸 |
| `save_fusion_model` | ./model | 模型保存路径 |

---

## 8. 推理流程

### 8.1 灰度图像融合

**文件**: [test.py](test.py)

```
输入: IR图像(灰度) + VIS图像(灰度)
  │
  ├── 加载模型 (TwoBranchesFusionNet)
  ├── 图像 → Tensor
  ├── forward_encoder(ir, vis) → fea_com
  ├── forward_MultiTask_branch(fea_com, fea_com, tag=2) → fea_fused
  ├── forward_mixed_decoder(fea_com, fea_fused) → out_y_or_gray
  └── out_y_or_gray × 255 → 保存
```

### 8.2 彩色图像融合 (YCbCr)

对于 RGB 输入，采用 **YCbCr 颜色空间**策略：

```
输入: IR图像 + VIS图像 (至少一个为RGB)
  │
  ├── RGB → YCbCr 转换
  │   ├── ir_img, ir_cb, ir_cr = rgb_to_ycbcr(ir_img)
  │   └── vis_img, vi_cb, vi_cr = rgb_to_ycbcr(vis_img)
  │
  ├── Y通道融合 (通过模型)
  │   └── fused_y = model(ir_y, vis_y)
  │
  ├── Cb/Cr通道融合
  │   ├── 双方都是RGB → fuse_cb_cr(vi_cb, vi_cr, ir_cb, ir_cr)
  │   ├── 仅IR是RGB → 使用IR的Cb/Cr
  │   └── 仅VIS是RGB → 使用VIS的Cb/Cr (默认)
  │
  └── YCbCr → RGB 转换并保存
```

**Cb/Cr 融合策略** (`fuse_cb_cr`): 基于色度显著性的加权平均：
```python
Cb[k,n] = (Cb1 * |Cb1-128| + Cb2 * |Cb2-128|) / (|Cb1-128| + |Cb2-128|)
```

### 8.3 遥感图像融合

遥感图像融合需要两步：

**Step 1** (Python): 分别融合多光谱的每个波段与全色图像
```bash
python test.py --test_ir_root "MS_band1" --test_vis_root "PAN" --save_path "outputsRemoteBand1"
python test.py --test_ir_root "MS_band2" --test_vis_root "PAN" --save_path "outputsRemoteBand2"
python test.py --test_ir_root "MS_band3" --test_vis_root "PAN" --save_path "outputsRemoteBand3"
python test.py --test_ir_root "MS_band4" --test_vis_root "PAN" --save_path "outputsRemoteBand4"
```

**Step 2** (Matlab): 直方图匹配后聚合各波段
- 对每个波段: 高斯滤波分解 → 基础层直方图匹配 + 细节层保留
- 聚合: `cat(3, band1, band2, band3, band4)` → 4通道遥感图像

---

## 9. 数据集模块

### 训练数据集

**文件**: [GIFNetDataset.py](GIFNetDataset.py) — `CustomDataset`

| 字段 | 路径 | 格式 | 说明 |
|------|------|------|------|
| `ir_img` | `{root}/infrared/train/{idx}.jpg` | 灰度 | 红外图像 |
| `vis_img` | `{root}/visible/train/{idx}.jpg` | 灰度 | 可见光图像 |
| `visNF_img` | `{root}/visible_focus_near/train/{idx}.jpg` | 灰度 | 近焦图像 (MFIF用) |
| `visFF_img` | `{root}/visible_focus_far/train/{idx}.jpg` | 灰度 | 远焦图像 (MFIF用) |

### 测试数据集

**文件**: [FuseDataset.py](FuseDataset.py)

| 类名 | 任务 | 输入路径 |
|------|------|----------|
| `TestDataset` | 通用灰度测试 | `ir/`, `vis_grayscale/` |
| `TestDataset_rgb` | RGB可见光测试 | `ir/`, `vis/` |
| `MFI_WHU_TestDataset` | MFIF (MFI-WHU) | `ir_y/`, `vis_y/` |
| `DSCIE_TestDataset` | MEIF (DSCIE) | `vis_d4_y/`, `ir_d4_y/` |
| `NIR_VIS_TestDataset` | NIR-VIS | `nir/test/`, `vis_y/test/` |
| `Harvard_TestDataset` | Medical (Harvard) | `ir_y/`, `vis/` |
| `Quickbird_TestDataset` | Remote (Quickbird) | `1/`~`4/`, `vis/` (.tif) |
| `COCOval2017_TestDataset` | COCO验证集 | 直接从root读取 |
| `COCOtrain2017_TrainDataset` | COCO训练集 | 直接从root读取 |
| `LLVIP2000_TrainDataset` | IVIF (LLVIP) | `ir/`, `vis/` |

---

## 10. 工具函数

**文件**: [utils.py](utils.py)

### 图像处理函数

| 函数 | 签名 | 说明 |
|------|------|------|
| `normalize_tensor` | `(tensor) → tensor` | 将张量归一化到 [0, 1] |
| `list_images` | `(directory) → (paths, names)` | 列出目录中的图像文件 (png/jpg/jpeg/bmp/tif) |
| `get_image` | `(path, h, w, flag) → ndarray` | 读取并缩放图像 (灰度/彩色) |
| `get_train_images` | `(paths, h, w, flag) → Tensor` | 批量读取图像并转为 Tensor |
| `save_image` | `(img_fusion, path)` | 保存融合结果图像 |
| `save_mat` | `(out, path)` | 保存为 .mat 格式 |

### 特征分析函数

| 函数 | 签名 | 说明 |
|------|------|------|
| `gradient` | `(x) → gradMap` | 计算 Laplacian 梯度图 (3×3 卷积核) |
| `gram_matrix` | `(y) → gram` | 计算 Gram 矩阵 (风格特征) |
| `calculate_entropy` | `(image) → float` | 计算图像信息熵 |
| `calculate_sd` | `(image) → float` | 计算图像标准差 |
| `save_metrics_to_txt` | `(path, entropy, variance)` | 保存评估指标到文本文件 |

### 数据加载函数

| 函数 | 签名 | 说明 |
|------|------|------|
| `load_dataset` | `(image_path, BATCH_SIZE, num_imgs) → (paths, batches)` | 加载训练数据集并分批 |
| `show_heatmap` | `(feature, path)` | 保存特征热力图 |

### 梯度卷积核

```python
kernel = [[1/8, 1/8, 1/8],
          [1/8, -1,  1/8],
          [1/8, 1/8, 1/8]]
```
这是一个 Laplacian 变体核，中心为 -1，周围为 1/8，用于计算图像梯度。

---

## 11. SSIM/MS-SSIM 模块

**文件**: [pytorch_msssim/__init__.py](pytorch_msssim/__init__.py)

### 函数

| 函数 | 说明 |
|------|------|
| `gaussian(window_size, sigma)` | 生成 1D 高斯核 |
| `create_window(window_size, channel)` | 生成 2D 高斯窗口 |
| `ssim(img1, img2, ...)` | 计算结构相似性 (SSIM) |
| `msssim(img1, img2, ...)` | 计算多尺度结构相似性 (MS-SSIM) |

### 类

| 类 | 说明 |
|----|------|
| `SSIM(nn.Module)` | SSIM 模块封装，可复用窗口 |
| `MSSSIM(nn.Module)` | MS-SSIM 模块封装 |

**MS-SSIM 权重**: `[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]` (5 个尺度)

---

## 12. 模块依赖关系图

```
train.py
├── GIFNet_model.TwoBranchesFusionNet     (模型)
├── GIFNetDataset.CustomDataset           (训练数据)
├── args.Args                             (配置)
├── utils                                 (工具函数)
├── testMat.showLossChart                 (损失可视化)
├── pytorch_msssim.msssim                 (MS-SSIM损失)
└── torchvision.models.densenet121        (特征提取)

test.py
├── GIFNet_model.TwoBranchesFusionNet     (模型)
├── args.Args                             (配置)
├── utils                                 (工具函数)
└── PIL / cv2                             (图像IO)

GIFNet_model.py
├── args.Args                             (配置)
├── utils                                 (工具函数)
├── timm.models.layers                    (to_2tuple, trunc_normal_)
└── torch.nn                              (神经网络组件)

GIFNetDataset.py
├── torch.utils.data.Dataset              (数据集基类)
└── PIL.Image                             (图像加载)

FuseDataset.py
├── torch.utils.data.Dataset              (数据集基类)
└── PIL.Image                             (图像加载)

utils.py
├── args.Args                             (配置)
├── cv2                                   (图像处理)
├── torch / torch.nn                      (张量与网络)
└── scipy.io                              (mat文件IO)

pytorch_msssim/
└── torch / torch.nn.functional           (张量运算)
```

---

## 13. 数据流图

### 训练数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                        训练数据流                                    │
│                                                                     │
│  CustomDataset                                                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐              │
│  │ img_ir   │ │ img_vi   │ │ img_NF   │ │ img_FF   │              │
│  │ (红外)   │ │ (可见光) │ │ (近焦)   │ │ (远焦)   │              │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘              │
│       │             │             │             │                    │
│       ▼─────────────▼             ▼─────────────▼                    │
│  ┌─────────────────┐       ┌─────────────────┐                     │
│  │  IVIF 编码器     │       │  MFIF 编码器     │                     │
│  │  encoder(ir,vi) │       │  encoder(NF,FF) │                     │
│  └────────┬────────┘       └────────┬────────┘                     │
│           │ fea_com_ivif            │ fea_com_mfif                  │
│           │                         │                               │
│           ▼────────────┬────────────▼                               │
│           ┌────────────┴────────────┐                               │
│           │  TransformerSpecific    │                               │
│           │  (跨任务交互)            │                               │
│           └────────────┬────────────┘                               │
│                        │ fea_fused                                  │
│           ┌────────────┴────────────┐                               │
│           │                         │                               │
│     ┌─────▼──────┐          ┌──────▼──────┐                        │
│     │ RecDecoder │          │  CNNDecoder  │                        │
│     │ → out_rec  │          │  → out_f     │                        │
│     └─────┬──────┘          └──────┬──────┘                        │
│           │                        │                                │
│           ▼                        ▼                                │
│     重建损失 (SSIM+MSE)      融合损失 (加权MSE)                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 推理数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                        推理数据流                                    │
│                                                                     │
│  输入图像                                                            │
│  ┌──────────┐ ┌──────────┐                                          │
│  │ IR 图像  │ │ VIS 图像 │                                          │
│  └────┬─────┘ └────┬─────┘                                          │
│       │             │                                                │
│       ▼ (可选YCbCr) ▼                                                │
│  ┌─────────────────┐                                                │
│  │  forward_encoder │ → fea_com                                     │
│  └────────┬────────┘                                                │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────────────┐                                       │
│  │ forward_MultiTask_branch │                                       │
│  │ (fea_com, fea_com, tag=2)│ → fea_fused                           │
│  └────────────┬─────────────┘                                       │
│               │                                                     │
│               ▼                                                     │
│  ┌──────────────────────┐                                           │
│  │ forward_mixed_decoder │ → out_y_or_gray                          │
│  └────────────┬─────────┘                                           │
│               │                                                     │
│               ▼ (可选YCbCr→RGB)                                     │
│          保存融合结果                                                 │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 14. 运行指南

### 14.1 环境配置

```bash
# 创建 Conda 环境
conda create -n GIFNet python=3.8.17
conda activate GIFNet

# 安装依赖
pip install -r requirements.txt
```

### 14.2 测试运行

预训练模型已包含在 `model/Final.model` 中。

**红外-可见光融合 (IVIF)**:
```bash
python test.py --test_ir_root "images/IVIF/ir" --test_vis_root "images/IVIF/vis" --save_path "outputsIVIF" --VIS_IS_RGB
```

**多聚焦融合 (MFIF)**:
```bash
python test.py --test_ir_root "images/MFIF/nf" --test_vis_root "images/MFIF/ff" --save_path "outputsMFIF" --IR_IS_RGB --VIS_IS_RGB
```

**多曝光融合 (MEIF)**:
```bash
python test.py --test_ir_root "images/MEIF/oe" --test_vis_root "images/MEIF/ue" --save_path "outputsMEIF" --IR_IS_RGB --VIS_IS_RGB
```

**医学图像融合 (Medical)**:
```bash
python test.py --test_ir_root "images/Medical/pet" --test_vis_root "images/Medical/mri" --save_path "outputsMedical" --IR_IS_RGB
```

**近红外-可见光融合 (NIR-VIS)**:
```bash
python test.py --test_ir_root "images/NIR-VIS/nir" --test_vis_root "images/NIR-VIS/vis" --save_path "outputsNIR-VIS" --VIS_IS_RGB
```

**遥感图像融合 (Remote)**:
```bash
# Step 1: 逐波段融合
python test.py --test_ir_root "images/Remote/MS_band1" --test_vis_root "images/Remote/PAN" --save_path "outputsRemoteBand1"
python test.py --test_ir_root "images/Remote/MS_band2" --test_vis_root "images/Remote/PAN" --save_path "outputsRemoteBand2"
python test.py --test_ir_root "images/Remote/MS_band3" --test_vis_root "images/Remote/PAN" --save_path "outputsRemoteBand3"
python test.py --test_ir_root "images/Remote/MS_band4" --test_vis_root "images/Remote/PAN" --save_path "outputsRemoteBand4"

# Step 2: Matlab 聚合
Matlab_SeparateChannelsIntoFused
```

**测试参数说明**:

| 参数 | 说明 |
|------|------|
| `--checkpoint` | 模型权重路径 (默认: `model/Final.model`) |
| `--test_ir_root` | 红外/第一模态图像目录 (必填) |
| `--test_vis_root` | 可见光/第二模态图像目录 (必填) |
| `--IR_IS_RGB` | 红外输入为 RGB 格式 (标志位) |
| `--VIS_IS_RGB` | 可见光输入为 RGB 格式 (标志位) |
| `--save_path` | 输出保存路径 (默认: `./outputs/`) |

### 14.3 训练运行

**1. 下载训练数据**:
- [百度网盘 (code: x2i6)](https://pan.baidu.com/s/16lCjucwC476dFuxtfFbP3g?pwd=x2i6)
- [Google Drive](https://drive.google.com/file/d/1REIsHqnXEmGGIs4SQoIquUJGzvHDDCUd/view?usp=sharing)

**2. 解压到 `train_data` 目录**

**3. 启动训练**:
```bash
python train.py --trainDataRoot "./train_data"
```

**训练输出**:
- 模型检查点: `./model/` (每 700 batch 保存一次)
- 损失曲线: `./model/loss_v1/` (.mat 格式 + .png 图表)
- 每 epoch 结束保存完整模型

---

## 附录: 关键类索引

| 类名 | 文件 | 行号 | 说明 |
|------|------|------|------|
| `Args` | args.py | 2 | 超参数配置类 |
| `RLN` | GIFNet_model.py | 18 | 修正层归一化 |
| `WindowAttention` | GIFNet_model.py | 81 | 窗口注意力 (跨任务) |
| `Attention` | GIFNet_model.py | 205 | 混合注意力模块 |
| `Mlp` | GIFNet_model.py | 430 | 前馈网络 |
| `TransformerBlock` | GIFNet_model.py | 460 | Transformer 块 |
| `BasicLayer` | GIFNet_model.py | 546 | 基础层 (跨任务混合) |
| `PatchEmbed` | GIFNet_model.py | 601 | Patch 嵌入 |
| `PatchUnEmbed` | GIFNet_model.py | 619 | Patch 反嵌入 |
| `TransformerNet` | GIFNet_model.py | 640 | Swin Transformer 主网络 |
| `ComplementFeatureFusionModule` | GIFNet_model.py | 700 | 互补特征融合 |
| `TransformerSpecificExtractor` | GIFNet_model.py | 726 | 任务特定提取器 |
| `CNNspecificDecoder` | GIFNet_model.py | 738 | CNN 融合解码器 |
| `ConvLayer` | GIFNet_model.py | 767 | 基础卷积层 |
| `SharedFeatureExtractor` | GIFNet_model.py | 785 | 共享特征提取器 |
| `ReconstructionDecoder` | GIFNet_model.py | 803 | 重建解码器 |
| `TwoBranchesFusionNet` | GIFNet_model.py | 827 | 主模型 |
| `CustomDataset` | GIFNetDataset.py | 10 | 训练数据集 |
| `TestDataset` | FuseDataset.py | 38 | 灰度测试数据集 |
| `TestDataset_rgb` | FuseDataset.py | 60 | RGB 测试数据集 |
| `MFI_WHU_TestDataset` | FuseDataset.py | 82 | MFIF 测试数据集 |
| `DSCIE_TestDataset` | FuseDataset.py | 104 | MEIF 测试数据集 |
| `NIR_VIS_TestDataset` | FuseDataset.py | 126 | NIR-VIS 测试数据集 |
| `Harvard_TestDataset` | FuseDataset.py | 148 | Medical 测试数据集 |
| `Quickbird_TestDataset` | FuseDataset.py | 170 | Remote 测试数据集 |
| `COCOval2017_TestDataset` | FuseDataset.py | 202 | COCO 验证数据集 |
| `COCOtrain2017_TrainDataset` | FuseDataset.py | 221 | COCO 训练数据集 |
| `LLVIP2000_TrainDataset` | FuseDataset.py | 240 | LLVIP 训练数据集 |
| `SSIM` | pytorch_msssim/__init__.py | 101 | SSIM 模块 |
| `MSSSIM` | pytorch_msssim/__init__.py | 124 | MS-SSIM 模块 |

## 附录: 关键函数索引

| 函数名 | 文件 | 说明 |
|--------|------|------|
| `window_partition` | GIFNet_model.py | 窗口分区 |
| `window_reverse` | GIFNet_model.py | 窗口还原 |
| `get_relative_positions` | GIFNet_model.py | 计算相对位置编码 |
| `save_feature_maps_as_images` | GIFNet_model.py | 保存特征图可视化 |
| `normalize_tensor` | utils.py | 张量归一化 |
| `list_images` | utils.py | 列出图像文件 |
| `gradient` | utils.py | 计算梯度图 |
| `load_dataset` | utils.py | 加载训练数据集 |
| `get_image` | utils.py | 读取单张图像 |
| `get_train_images` | utils.py | 批量读取训练图像 |
| `save_image` | utils.py | 保存融合图像 |
| `calculate_entropy` | utils.py | 计算信息熵 |
| `calculate_sd` | utils.py | 计算标准差 |
| `gram_matrix` | utils.py | 计算 Gram 矩阵 |
| `show_heatmap` | utils.py | 保存特征热力图 |
| `load_model` | test.py | 加载融合模型 |
| `run` | test.py | 执行单次融合推理 |
| `rgb_to_ycbcr` | test.py | RGB→YCbCr 颜色空间转换 |
| `ycbcr_to_rgb` | test.py | YCbCr→RGB 颜色空间转换 |
| `fuse_cb_cr` | test.py | Cb/Cr 通道融合 |
| `lossChartSave` | train.py | 保存损失曲线 |
| `showLossChart` | testMat.py | 绘制损失曲线图 |
| `gaussian` | pytorch_msssim/__init__.py | 生成高斯核 |
| `create_window` | pytorch_msssim/__init__.py | 创建高斯窗口 |
| `ssim` | pytorch_msssim/__init__.py | 计算 SSIM |
| `msssim` | pytorch_msssim/__init__.py | 计算 MS-SSIM |
