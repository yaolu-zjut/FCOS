
from functools import partial
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import math
import torch
import pickle
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder


#CNN1D
class ResNet1D(nn.Module):
    def __init__(self, dataset='radio128'):
        super(ResNet1D, self).__init__()
        self.conv1 = ResidualStack(1, kernel_size=(2, 3), pool_size=(2, 2), first=True)
        self.conv2 = ResidualStack(32, kernel_size=3, pool_size=2)
        self.conv3 = ResidualStack(32, kernel_size=3, pool_size=2)
        self.conv4 = ResidualStack(32, kernel_size=3, pool_size=2)
        self.conv5 = ResidualStack(32, kernel_size=3, pool_size=2)
        self.conv6 = ResidualStack(32, kernel_size=3, pool_size=2)
        if dataset in ['radio128', 'all_radio128']:
            num_classes = 11
            self.dense = nn.Linear(64, 128)
        elif dataset == 'all_radio128b':
            num_classes = 10
            self.dense = nn.Linear(64, 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == 'all_radio512':
            num_classes = 12
            self.dense = nn.Linear(256, 128)
        elif dataset == 'radio1024':
            num_classes = 24
            self.dense = nn.Linear(512, 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x = self.conv1(x)
        x = self.conv1(x.unsqueeze(dim=1)).squeeze(dim=2)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x).view(x.size(0), -1)
        x = self.classfier(self.drop(self.dense(x)))
        # print(x.ndim)
        return x

class ResidualStack(nn.Module):

    def __init__(self, in_channel, kernel_size, pool_size, first=False):
        super(ResidualStack, self).__init__()
        mid_channel = 32
        padding = 1
        if first:
            conv = nn.Conv2d
            pool = nn.MaxPool2d
            self.conv1 = conv(in_channel, mid_channel, kernel_size=1, padding=0, bias=False)
            self.conv2 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(1, padding), bias=False)
            self.conv3 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(0, padding), bias=False)
            self.conv4 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(1, padding), bias=False)
            self.conv5 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(0, padding), bias=False)
            self.pool = pool(kernel_size=pool_size, stride=pool_size)
        else:
            conv = nn.Conv1d
            pool = nn.MaxPool1d
            self.conv1 = conv(in_channel, mid_channel, kernel_size=1, padding=0, bias=False)
            self.conv2 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv3 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv4 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv5 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.pool = pool(kernel_size=pool_size, stride=pool_size)

    def forward(self, x):
        # residual 1
        x = self.conv1(x)
        shortcut = x
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x += shortcut
        x = F.relu(x)

        # residual 2
        shortcut = x
        x = self.conv4(x)
        x = F.relu(x)
        x = self.conv5(x)
        x += shortcut
        x = F.relu(x)
        x = self.pool(x)
        return x


class ResNet1D_pruned(nn.Module):
    def __init__(self, PR=0.5,dataset='all_radio128'):
        super(ResNet1D_pruned, self).__init__()
        self.conv1 = ResidualStack_pruned(1, kernel_size=(2, 3), pool_size=(2, 2),PR=PR, first=True)
        self.conv2 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv3 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv4 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv5 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv6 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        if dataset in ['radio128', 'all_radio128']:
            num_classes = 11
            self.dense = nn.Linear(2*int(32*(1-PR)), 128)
        elif dataset == 'all_radio128b':
            num_classes = 10
            self.dense = nn.Linear(2*int(32*(1-PR)), 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == 'all_radio512':
            num_classes = 12
            self.dense = nn.Linear(8*int(32*(1-PR)), 128)
        elif dataset == 'radio1024':
            num_classes = 24
            self.dense = nn.Linear(16*int(32*(1-PR)), 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x = self.conv1(x)
        #print(f"x1{x.unsqueeze(dim=1).shape}")
        x = self.conv1(x.unsqueeze(dim=1)).squeeze(dim=2)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv6(x).view(x.size(0), -1)
        x = self.classfier(self.drop(self.dense(x)))
        # print(x.ndim)
        return x
class ResNet1D_pruned_5cov(nn.Module):
    def __init__(self, PR=0.5,dataset= 'all_radio128'):
        super(ResNet1D_pruned_5cov, self).__init__()
        self.conv1 = ResidualStack_pruned(1, kernel_size=(2, 3), pool_size=(2, 2),PR=PR, first=True)
        self.conv2 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv3 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv4 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv5 = ResidualStack_pruned(int(32 * (1 - PR)), kernel_size=3, pool_size=2, PR=PR)
        if dataset in ['radio128', 'all_radio128']:
            num_classes = 11
            self.dense = nn.Linear(4*int(32*(1-PR)), 128)
        elif dataset == 'all_radio128b':
            num_classes = 10
            self.dense = nn.Linear(4*int(32*(1-PR)), 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == 'all_radio512':
            num_classes = 12
            self.dense = nn.Linear(16*int(32*(1-PR)), 128)
        elif dataset == 'radio1024':
            num_classes = 24
            self.dense = nn.Linear(32*int(32*(1-PR)), 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x = self.conv1(x)
        #print(f"x1{x.unsqueeze(dim=1).shape}")
        x = self.conv1(x.unsqueeze(dim=1)).squeeze(dim=2)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x).view(x.size(0), -1)
        x = self.classfier(self.drop(self.dense(x)))
        # print(x.ndim)
        return x
class ResNet1D_pruned_4cov(nn.Module):
    def __init__(self, PR=0.5,dataset= 'all_radio128'):
        super(ResNet1D_pruned_4cov, self).__init__()
        self.conv1 = ResidualStack_pruned(1, kernel_size=(2, 3), pool_size=(2, 2),PR=PR, first=True)
        self.conv2 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv3 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv4 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        if dataset in ['radio128', 'all_radio128']:
            num_classes = 11
            self.dense = nn.Linear(8*int(32*(1-PR)), 128)
        elif dataset == 'all_radio128b':
            num_classes = 10
            self.dense = nn.Linear(8*int(32*(1-PR)), 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == 'all_radio512':
            num_classes = 12
            self.dense = nn.Linear(32*int(32*(1-PR)), 128)
        elif dataset == 'radio1024':
            num_classes = 24
            self.dense = nn.Linear(64*int(32*(1-PR)), 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x = self.conv1(x)
        #print(f"x1{x.unsqueeze(dim=1).shape}")
        x = self.conv1(x.unsqueeze(dim=1)).squeeze(dim=2)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x).view(x.size(0), -1)
        x = self.classfier(self.drop(self.dense(x)))
        # print(x.ndim)
        return x
class ResNet1D_pruned_3cov(nn.Module):
    def __init__(self, PR=0.5,dataset= 'all_radio128'):
        super(ResNet1D_pruned_3cov, self).__init__()
        self.conv1 = ResidualStack_pruned(1, kernel_size=(2, 3), pool_size=(2, 2),PR=PR, first=True)
        self.conv2 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv3 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        if dataset in ['radio128', 'all_radio128']:
            num_classes = 11
            self.dense = nn.Linear(8*int(32*(1-PR)), 128)
        elif dataset == 'all_radio128b':
            num_classes = 10
            self.dense = nn.Linear(8*int(32*(1-PR)), 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == 'all_radio512':
            num_classes = 12
            self.dense = nn.Linear(64*int(32*(1-PR)), 128)
        elif dataset == 'radio1024':
            num_classes = 24
            self.dense = nn.Linear(128*int(32*(1-PR)), 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x = self.conv1(x)
        #print(f"x1{x.unsqueeze(dim=1).shape}")
        x = self.conv1(x.unsqueeze(dim=1)).squeeze(dim=2)
        x = self.conv2(x)
        x = self.conv3(x).view(x.size(0), -1)
        x = self.classfier(self.drop(self.dense(x)))
        # print(x.ndim)
        return x


#CNN1D_pruned
class ResidualStack_pruned(nn.Module):

    def __init__(self, in_channel, kernel_size, pool_size,PR, first=False):
        super(ResidualStack_pruned, self).__init__()
        mid_channel = int(32*(1-PR))
        padding = 1
        if first:
            conv = nn.Conv2d
            pool = nn.MaxPool2d
            self.conv1 = conv(in_channel,mid_channel , kernel_size=1, padding=0, bias=False)
            self.conv2 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(1, padding), bias=False)
            self.conv3 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(0, padding), bias=False)
            self.conv4 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(1, padding), bias=False)
            self.conv5 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=(0, padding), bias=False)
            self.pool = pool(kernel_size=pool_size, stride=pool_size)
        else:
            conv = nn.Conv1d
            pool = nn.MaxPool1d
            self.conv1 = conv(in_channel, mid_channel, kernel_size=1, padding=0, bias=False)
            self.conv2 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv3 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv4 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.conv5 = conv(mid_channel, mid_channel, kernel_size=kernel_size, padding=padding, bias=False)
            self.pool = pool(kernel_size=pool_size, stride=pool_size)

    def forward(self, x):
        # residual 1
        x = self.conv1(x)
        shortcut = x
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x += shortcut
        x = F.relu(x)

        # residual 2
        shortcut = x
        x = self.conv4(x)
        x = F.relu(x)
        x = self.conv5(x)
        x += shortcut
        x = F.relu(x)
        x = self.pool(x)
        return x

#resnet8
def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, cfg, stride=1, downsample=None):
        # cfg should be a number in this case
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, cfg, stride)
        self.bn1 = nn.BatchNorm2d(cfg)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(cfg, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


def downsample_basic_block(x, planes):
    x = F.adaptive_avg_pool2d(x, (1, 1))
    #x = nn.AvgPool2d(2,2)(x)
    #print(f"x.size(1)={x.size(1)}, planes={planes}")
    zero_pads = torch.Tensor(
        x.size(0), planes - x.size(1), x.size(2), x.size(3)).zero_()
    if isinstance(x.data, torch.cuda.FloatTensor):
        zero_pads = zero_pads.cuda()

    out = Variable(torch.cat([x.data, zero_pads], dim=1))

    return out


class ResNet(nn.Module):

    def __init__(self, depth, dataset='all_radio512', cfg=None):
        super(ResNet, self).__init__()
        # Model type specifies number of layers for CIFAR-10 model
        assert (depth - 2) % 6 == 0, 'depth should be 6n+2'
        n = (depth - 2) // 6

        block = BasicBlock
        if cfg == None:
            cfg = [[16]*n, [32]*n, [64]*n]
            cfg = [item for sub_list in cfg for item in sub_list]

        self.cfg = cfg

        self.inplanes = 16
        #self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1,bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 16, n, cfg=cfg[0:n])
        self.layer2 = self._make_layer(block, 32, n, cfg=cfg[n:2*n], stride=2)
        self.layer3 = self._make_layer(block, 64, n, cfg=cfg[2*n:3*n], stride=2)
        self.avgpool = nn.AvgPool2d(8)
        if dataset == 'all_radio128':
            num_classes = 11
            self.fc = nn.Linear(64 * block.expansion, num_classes)
        elif dataset == 'all_radio512':
            num_classes = 12
            self.fc = nn.Linear(64 * block.expansion, num_classes)
        elif dataset == 'radio1024':
            num_classes = 24
            self.fc = nn.Linear(64 * block.expansion, num_classes)


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, cfg, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = partial(downsample_basic_block, planes=planes*block.expansion)

        layers = []
        layers.append(block(self.inplanes, planes, cfg[0], stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, cfg[i]))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)    # 32x32

        x = self.layer1(x)  # 32x32
        x = self.layer2(x)  # 16x16
        x = self.layer3(x)  # 8x8
        x = F.adaptive_avg_pool2d(x, (1, 1))
        #x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


#resnet_pruned
class ResNet_pruned(nn.Module):

    def __init__(self, depth, PR=0.5,dataset='all_radio512', cfg=None):
        super(ResNet_pruned, self).__init__()
        # Model type specifies number of layers for CIFAR-10 model
        assert (depth - 2) % 6 == 0, 'depth should be 6n+2'
        n = (depth - 2) // 6

        block = BasicBlock
        if cfg == None:
            #cfg = [[16]*n, [32]*n, [64]*n]
            cfg = [[int(16*(1-PR))] * n, [int(32*(1-PR))] * n, [int(64*(1-PR))] * n]
            cfg = [item for sub_list in cfg for item in sub_list]

        self.cfg = cfg

        self.inplanes = int(16*(1-PR))
        #self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Conv2d(1, int(16*(1-PR)), kernel_size=3, padding=1,bias=False)
        self.bn1 = nn.BatchNorm2d(int(16*(1-PR)))
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, int(16*(1-PR)), n, cfg=cfg[0:n])
        self.layer2 = self._make_layer(block, int(32*(1-PR)), n, cfg=cfg[n:2*n], stride=2)
        self.layer3 = self._make_layer(block, int(64*(1-PR)), n, cfg=cfg[2*n:3*n], stride=2)
        self.avgpool = nn.AvgPool2d(8)
        if dataset == 'all_radio128':
            num_classes = 11
            self.fc = nn.Linear(int(64*(1-PR)) * block.expansion, num_classes)
        elif dataset == 'all_radio512':
            num_classes = 12
            self.fc = nn.Linear(int(64*(1-PR)) * block.expansion, num_classes)
        elif dataset == 'radio1024':
            num_classes = 24
            self.fc = nn.Linear(int(64*(1-PR)) * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, cfg, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = partial(downsample_basic_block, planes=planes*block.expansion)
            #downsample = partial(downsample_basic_block, planes=max(self.inplanes, planes))

        layers = []
        layers.append(block(self.inplanes, planes, cfg[0], stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, cfg[i]))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)    # 32x32

        x = self.layer1(x)  # 32x32
        x = self.layer2(x)  # 16x16
        x = self.layer3(x)  # 8x8
        x = F.adaptive_avg_pool2d(x, (1, 1))
        #x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

#VTCNN2
class VTCNN2(nn.Module):
    def __init__(self, cfg=None):
        super(VTCNN2, self).__init__()
        if cfg == None:
            cfg = [[256] * 1]
            cfg = [item for sub_list in cfg for item in sub_list]

        self.cfg = cfg
        self.conv1 = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.ZeroPad2d(padding=(2, 2)),
            nn.Conv2d(in_channels=1, out_channels=cfg[0], kernel_size=(1, 3)),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(cfg[0]),
            nn.ZeroPad2d(padding=(2, 2)),
            nn.Conv2d(in_channels=cfg[0], out_channels=80, kernel_size=(2, 3)),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(10560, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(256, 11)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

#VTCNN2_pruned
class VTCNN2_pruned(nn.Module):
    def __init__(self, PR,cfg=None):
        super(VTCNN2_pruned, self).__init__()
        if cfg == None:
            cfg = [[int(256*(1-PR))] * 1]
            cfg = [item for sub_list in cfg for item in sub_list]

        self.cfg = cfg
        self.conv1 = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.ZeroPad2d(padding=(2, 2)),
            nn.Conv2d(in_channels=1, out_channels=cfg[0], kernel_size=(1, 3)),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(cfg[0]),
            nn.ZeroPad2d(padding=(2, 2)),
            nn.Conv2d(in_channels=cfg[0], out_channels=int(80*(1-PR)), kernel_size=(2, 3)),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.fc1 = nn.Sequential(
            nn.Linear(132*int(80*(1-PR)), 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(256, 11)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x




class SignalDataset(Dataset):
    def __init__(self, file_path):
        with open(file_path, 'rb') as f:
            data_dict = pickle.load(f)
        self.signals = data_dict['signals']
        self.modulation_types = data_dict['modulation_types']
        self.snrs = data_dict['snrs']

        # 使用LabelEncoder将调制类型标签编码为数字
        self.label_encoder = LabelEncoder()
        self.modulation_types = self.label_encoder.fit_transform(self.modulation_types)

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = torch.tensor(self.signals[idx], dtype=torch.float32)
        #signal = signal.unsqueeze(0)
        label = torch.tensor(self.modulation_types[idx], dtype=torch.long)
        return signal, label

#########signet50########


