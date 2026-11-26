import torch.nn as nn


class ConvBlock(nn.Module):
    """普通网络和残差网络共用相同的卷积分支"""

    def __init__(self, channels, residual):
        super().__init__()
        self.residual = residual
        # 两层卷积保持通道数和空间尺寸一致，便于与输入直接相加
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        features = self.branch(x)
        # 残差版本加入恒等连接，两种版本均在分支输出后执行激活
        if self.residual:
            features = features + x
        return features.relu()


class Classifier(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        layers = []
        in_channels = 3
        # 逐阶段增加通道数，后两个阶段开始前将空间尺寸减半
        for channels in (32, 64, 128):
            if in_channels != 3:
                layers.append(nn.MaxPool2d(2))
            # 先调整通道，再接普通或残差双卷积分支
            layers.extend([
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(), ConvBlock(channels, residual),
            ])
            in_channels = channels
        self.features = nn.Sequential(*layers)
        # 全局平均池化将每个通道汇总为一个数，再映射到十个类别
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, 10)

    def classify(self, features):
        # 单独提供特征图到类别得分的接口，供 Grad-CAM 反向求梯度
        return self.head(self.pool(features).flatten(1))

    def forward(self, x):
        return self.classify(self.features(x))
