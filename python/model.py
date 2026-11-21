"""ResNet-8 for CIFAR-10 — MLPerf Tiny image-classification topology, in PyTorch.

Topology (input 3x32x32, values in [0, 1], no mean/std normalization):
    conv0   : 3x3, 16, s1, BN, ReLU                         -> 16x32x32
    stack1  : [3x3,16,s1,BN,ReLU] -> [3x3,16,s1,BN]  + identity           -> ReLU -> 16x32x32
    stack2  : [3x3,32,s2,BN,ReLU] -> [3x3,32,s1,BN]  + 1x1 conv,32,s2      -> ReLU -> 32x16x16
    stack3  : [3x3,64,s2,BN,ReLU] -> [3x3,64,s1,BN]  + 1x1 conv,64,s2      -> ReLU -> 64x8x8
    pool    : global average pool 8x8                         -> 64
    fc      : dense 64 -> 10                                  -> logits

Differences from the Keras MLPerf Tiny reference (documented on purpose):
  * PyTorch symmetric padding=1 for stride-2 3x3 convs (Keras 'same' pads bottom/right only).
  * Shortcut 1x1 convs have a bias and no BN (same as MLPerf), main-path convs have no bias (BN follows).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicStack(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, 0, bias=True)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = x if self.shortcut is None else self.shortcut(x)
        return F.relu(y + s)


class ResNet8(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv0 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(16)
        self.stack1 = BasicStack(16, 16, 1)
        self.stack2 = BasicStack(16, 32, 2)
        self.stack3 = BasicStack(32, 64, 2)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn0(self.conv0(x)))
        x = self.stack1(x)
        x = self.stack2(x)
        x = self.stack3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = ResNet8()
    print(m)
    print("parameters:", count_params(m))
    print("output shape:", tuple(m(torch.zeros(1, 3, 32, 32)).shape))
