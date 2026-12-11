import torch
from torch import nn
from torch.nn import functional as F


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class SEBlock(nn.Module):
    def __init__(self, channel, config):
        super().__init__()
        reduced = max(config['minimum_channels'], channel // config['reduction'])
        self.avg_pool = nn.AdaptiveAvgPool2d(config['pool_size'])
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced, bias=config['bias']),
            nn.ReLU(inplace=config['relu_inplace']),
            nn.Linear(reduced, channel, bias=config['bias']), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y


class DynamicBasicBlock(nn.Module):
    def __init__(self, in_planes, planes, config, stride=1, downsample=None, act_fn=None):
        super().__init__()
        conv = config['block_conv']
        self.conv1 = nn.Conv2d(in_planes, planes, conv['kernel'], stride,
                               conv['padding'], bias=conv['bias'])
        self.bn1 = nn.BatchNorm2d(planes, **config['batch_norm'])
        self.conv2 = nn.Conv2d(planes, planes, conv['kernel'], conv['second_stride'],
                               conv['padding'], bias=conv['bias'])
        self.bn2 = nn.BatchNorm2d(planes, **config['batch_norm'])
        self.se = SEBlock(planes, config['se'])
        self.act = act_fn if act_fn else nn.ReLU(inplace=config['activation_inplace'])
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += identity
        return self.act(out)


class OptimizedFatigueNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config['activation'] == 'mish':
            self.act_fn = Mish()
        elif config['activation'] == 'silu':
            self.act_fn = nn.SiLU(inplace=config['activation_inplace'])
        else:
            self.act_fn = nn.ReLU(inplace=config['activation_inplace'])
        self.filters = [int(x * config['width_multiplier']) for x in config['base_channels']]
        self.inplanes = self.filters[0]
        stem = config['stem']
        self.conv1 = nn.Conv2d(config['input_channels'], self.filters[0], stem['kernel'],
                               stem['stride'], stem['padding'], bias=stem['bias'])
        self.bn1 = nn.BatchNorm2d(self.filters[0], **config['batch_norm'])
        self.maxpool = nn.MaxPool2d(*config['max_pool'])
        self.layer1 = self._make_layer(self.filters[0], config['layers'][0], config['stage_strides'][0])
        self.layer2 = self._make_layer(self.filters[1], config['layers'][1], config['stage_strides'][1])
        self.layer3 = self._make_layer(self.filters[2], config['layers'][2], config['stage_strides'][2])
        self.layer4 = self._make_layer(self.filters[3], config['layers'][3], config['stage_strides'][3])
        self.avgpool = nn.AdaptiveAvgPool2d(tuple(config['average_pool']))
        self.fc = nn.Linear(self.filters[3], config['output_channels'], bias=config['output_bias'])

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, self.config['shortcut_kernel'], stride,
                          bias=self.config['shortcut_bias']),
                nn.BatchNorm2d(planes, **self.config['batch_norm']))
        layers = [DynamicBasicBlock(self.inplanes, planes, self.config, stride, downsample, self.act_fn)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(DynamicBasicBlock(self.inplanes, planes, self.config, 1, None, self.act_fn))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.act_fn(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))
