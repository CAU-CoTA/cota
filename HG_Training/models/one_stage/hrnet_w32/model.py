"""Pose HRNet-W32 topology (Sun et al., CVPR 2019), with a document heatmap head."""
from torch import nn
from torch.nn import functional as F


def conv_bn(inputs, outputs, kernel=3, stride=1, *, relu=True):
    layers = [nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
              nn.BatchNorm2d(outputs)]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(conv_bn(channels, channels), conv_bn(channels, channels, relu=False))

    def forward(self, x):
        return F.relu(x + self.body(x))


class Bottleneck(nn.Module):
    """The initial residual stage has width 64 and expansion four."""
    def __init__(self, inputs):
        super().__init__()
        self.body = nn.Sequential(conv_bn(inputs, 64, 1), conv_bn(64, 64), conv_bn(64, 256, 1, relu=False))
        self.skip = nn.Identity() if inputs == 256 else conv_bn(inputs, 256, 1, relu=False)

    def forward(self, x):
        return F.relu(self.skip(x) + self.body(x))


def fusion_path(widths, source, target):
    channels = widths[source]
    if source == target:
        return nn.Identity()
    if source > target:
        return nn.Sequential(conv_bn(channels, widths[target], 1, relu=False),
                             nn.Upsample(scale_factor=2 ** (source - target), mode="nearest"))

    layers = []
    for level in range(source + 1, target + 1):
        last = level == target
        layers.append(conv_bn(channels, widths[target] if last else channels, stride=2, relu=not last))
    return nn.Sequential(*layers)


class HighResolutionModule(nn.Module):
    def __init__(self, widths, final=False):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(*(BasicBlock(width) for _ in range(4))) for width in widths
        )
        targets = 1 if final else len(widths)
        self.fusion = nn.ModuleList(
            nn.ModuleList(fusion_path(widths, source, target) for source in range(len(widths)))
            for target in range(targets)
        )

    def forward(self, inputs):
        branches = [branch(x) for branch, x in zip(self.branches, inputs, strict=True)]
        outputs = []
        for paths in self.fusion:
            fused = paths[0](branches[0])
            for i in range(1, len(branches)):
                fused = fused + paths[i](branches[i])
            outputs.append(F.relu(fused))
        return outputs


class HRNetW32(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.output_size = architecture["output_size"]
        self.stem = nn.Sequential(conv_bn(3, 64, stride=2), conv_bn(64, 64, stride=2))
        self.stage1 = nn.Sequential(Bottleneck(64), *(Bottleneck(256) for _ in range(3)))
        self.transition1 = nn.ModuleList([conv_bn(256, 32), conv_bn(256, 64, stride=2)])
        self.stage2 = HighResolutionModule((32, 64))
        self.transition2 = conv_bn(64, 128, stride=2)
        self.stage3 = nn.Sequential(*(HighResolutionModule((32, 64, 128)) for _ in range(4)))
        self.transition3 = conv_bn(128, 256, stride=2)
        self.stage4 = nn.Sequential(*(HighResolutionModule((32, 64, 128, 256), final=i == 2) for i in range(3)))
        self.head = nn.Conv2d(32, architecture["heatmap_channels"], 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, std=0.001)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, image):
        features = self.stage1(self.stem(image))
        branches = self.stage2([projection(features) for projection in self.transition1])
        branches = self.stage3([*branches, self.transition2(branches[-1])])
        high_resolution = self.stage4([*branches, self.transition3(branches[-1])])[0]
        logits = self.head(high_resolution)
        logits = F.interpolate(logits, size=(self.output_size, self.output_size), mode="bilinear", align_corners=False)
        return {"heatmaps": logits.sigmoid()}
