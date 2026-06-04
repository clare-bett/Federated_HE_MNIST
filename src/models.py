"""
极简 CNN 模型：LightCNN

结构: Conv2d → ReLU → MaxPool2d → Flatten → Linear
参数量严格控制在 10,000 以内。

参数计算（kernel_size=3, out_channels=5, 无 padding）:
  输入: 1×28×28
  Conv2d(1, 5, 3):  1×5×3×3 + 5 = 50
  输出: 5×26×26 → MaxPool → 5×13×13
  Linear(5×13×13, 10):  845×10 + 10 = 8460
  总计: 50 + 8460 = 8510 < 10,000 ✓
"""

import torch
import torch.nn as nn


class LightCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=5, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc = nn.Linear(5 * 13 * 13, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


def validate_param_count(model: nn.Module, limit: int = 10_000) -> int:
    """断言模型参数量不超过 limit，返回实际参数量。"""
    total = sum(p.numel() for p in model.parameters())
    assert total <= limit, (
        f"参数量 {total} 超过限制 {limit}！"
    )
    print(f"模型参数量: {total}  (限制: {limit}) [OK]")
    return total


if __name__ == "__main__":
    model = LightCNN()
    total = validate_param_count(model)
    # 验证前向传播
    dummy = torch.randn(2, 1, 28, 28)
    out = model(dummy)
    print(f"输入: {dummy.shape} → 输出: {out.shape}")
