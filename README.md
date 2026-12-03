# 息肉图像分割项目

本项目使用 PyTorch 实现息肉二分类语义分割。模型是基于 CNN 的 U-Net 结构，用于逐像素预测息肉区域。

## 数据集来源

本项目使用的是 Kaggle 上的 **CVC-ClinicDB** 数据集：

<https://www.kaggle.com/datasets/balraj98/cvcclinicdb?resource=download>

当前项目从该数据集中整理并使用 612 对原图和对应的 Ground Truth Mask。

类别说明：

- `0`：背景
- `1`：息肉

## 当前使用的数据集

当前项目使用完整的612对数据集。

```text
总数据：612 对图像和 Mask
训练集：492 对
验证集：63 对
测试集：57 对
```


## 模型说明

当前模型是基于 CNN 的 U-Net 图像分割网络，使用 PyTorch 编写，输出二值息肉 Mask。

默认训练参数：

```python
EPOCHS = 100
BATCH_SIZE = 8
IMAGE_SIZE = 256
THRESHOLD = 0.5
```

所有可修改参数都在 `config.py` 中。

## 开始训练

使用 `py310` 环境运行：

```powershell
cd "C:\Users\30236\Desktop\港城入学资料\6145\cnn_segmentation_1_3"
conda run -n py310 python .\train_cnn.py
```
也可以直接运行"train_cnn.py"

如果 CUDA 可用，程序会自动使用 NVIDIA GPU；否则使用 CPU。

训练过程中，如果验证集 Dice 提高，就会保存最佳模型权重：

```text
best_cnn_unet.pt
```

## 启动 UI

UI 使用本地最佳模型权重，可以实现：

- 选择息肉图片；
- 选择其他本地 PyTorch 模型权重；
- 自动寻找对应的真实 Mask；
- 手动选择真实 Mask；
- 显示原图、真实 Mask、预测 Mask 和预测叠加效果；
- 自动计算病灶面积占比；
- 输出辅助参考分级提示；
- 保存预测 Mask 和叠加结果。

使用命令启动：

```powershell
conda run -n py310 python .\inference_ui.py
```

也可以直接双击：

```text
启动息肉分割UI.vbs
```

如果需要查看错误信息，可以双击：

```text
启动息肉分割UI.bat
```

## 面积占比辅助分级

UI 会根据预测 Mask 计算病灶像素占整张图像的比例，并给出辅助参考等级。当前参考阈值位于 `config.py`：

```python
AREA_GRADE_THRESHOLDS = (
    (0.05, "Level 1 - Low"),
    (0.20, "Level 2 - Moderate"),
    (1.0, "Level 3 - High"),
)
```


