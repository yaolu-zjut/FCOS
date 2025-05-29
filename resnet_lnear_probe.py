from train import prepare_data
import argparse
import time
import copy
from tqdm import tqdm
import logging
import os
from functools import partial
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import math
import torch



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
        features = []
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)    # 32x32
        features.append(x)
        for layer in self.layer1:
            x = layer(x)
            features.append(x)
        for layer in self.layer2:
            x = layer(x)
            features.append(x)
        for layer in self.layer3:
            x = layer(x)
            features.append(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        #x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x, features

class LinearProbe(nn.Module):
    def __init__(self, feature_dim, dataset='all_radio512'):
        super(LinearProbe, self).__init__()
        if dataset == 'all_radio128':
            num_classes=11
            self.fc = nn.Linear(feature_dim, num_classes)
        elif dataset == 'all_radio512':
            num_classes = 12
            self.fc = nn.Linear(feature_dim, num_classes)
        elif dataset == 'radio1024':
            num_classes = 24
            self.fc = nn.Linear(feature_dim, num_classes)
    def forward(self, x):
        return self.fc(x)


def train_model(args, batch_signal, dataset_sizes, model, criterion, optimizer, scheduler, num_epochs,device):
    since = time.time()  # 开始训练的时间
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    for epoch in range(num_epochs):
        logging.info('Epoch {}/{}'.format(epoch, num_epochs - 1))
        logging.info('-' * 10)
        # Each epoch has a training and validation phase
        for phase in ['train', 'test']:
            if phase == 'train':
                # scheduler.step()
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0
            signal_num = 0
            # Iterate over data.
            pbar = tqdm(batch_signal[phase])
            for inputs, labels in pbar:
                inputs = inputs.to(device)  # (batch_size, 2, 128)
                labels = labels.to(device)  # (batch_size, )
                # zero the parameter gradients
                optimizer.zero_grad()
                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    if args.model == 'CNN1D' or args.model == 'SigNet50':
                        outputs = model(inputs)
                        _, preds = torch.max(outputs[0], 1)
                        loss = criterion(outputs[0], labels)
                    else:
                        l1_regularization = torch.tensor(0.).to(device)
                        for param in model.parameters():
                            l1_regularization += torch.norm(param, 1)
                        outputs = model(inputs)
                        _, preds = torch.max(outputs[0], 1)
                        loss = criterion(outputs[0], labels) + 0.0001 * l1_regularization

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                signal_num += inputs.size(0)
                # 在进度条的右边实时显示数据集类型、loss值和精度
                epoch_loss = running_loss / signal_num
                epoch_acc = running_corrects.double() / signal_num
                pbar.set_postfix({'Set': '{}'.format(phase),
                                  'Loss': '{:.4f}'.format(epoch_loss),
                                  'Acc': '{:.4f}'.format(epoch_acc)})
                # logging.info('\r{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc), end=' ')
            if phase == 'train':
                scheduler.step()
            # 显示该轮的loss和精度
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            logging.info('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

            # deep copy the model
            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
            # 保存当前的训练集精度、测试集精度和最高测试集精度
            'train'
        # 保存测试精度最高时的模型参数
        # if not os.path.exists('./pretrained_signal/result'):
        #     os.mkdir('./pretrained_signal/result')
        # torch.save(best_model_wts, "./pretrained_signal/result/{}_{}_best_lr={}_{}.pth".format(args.dataset, args.model, args.lr, args.initialize))
        # logging.info('Best test Acc: {:4f}'.format(best_acc))

    time_elapsed = time.time() - since
    logging.info('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    logging.info('Best test Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)
    return best_acc,model


def train_lnear_probe(probe, train_loader, feature_idx, device, epochs=5, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)

    probe.train()
    for epoch in range(epochs):
        total_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            # 只获取特定层的特征
            with torch.no_grad():
                _, features = model(inputs)
                features = features[feature_idx].view(inputs.size(0), -1)  # 展平
                # print(f"feat{features.shape}")
            optimizer.zero_grad()
            outputs = probe(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        logging.info(f"Epoch {epoch+1}, Feature {feature_idx}, Loss: {total_loss/len(train_loader):.4f}")


def test_lnear_probe(probe, test_loader, feature_idx, device):
    correct = 0
    total = 0

    probe.eval()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            _, features = model(inputs)
            features = features[feature_idx].view(inputs.size(0), -1)

            outputs = probe(features)
            predicted = torch.argmax(outputs, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100
    logging.info(f"Feature {feature_idx}: Accuracy = {accuracy:.2f}%")
    return accuracy


def test_model(args, batch_signal, dataset_sizes, model, criterion, device):
    since = time.time()  # 记录开始时间
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    logging.info('Testing Model')
    logging.info('-' * 10)

    model.eval()  # 设置为评估模式
    running_loss = 0.0
    running_corrects = 0
    signal_num = 0

    pbar = tqdm(batch_signal['test'])
    for inputs, labels in pbar:
        inputs = inputs.to(device)  # (batch_size, 2, 128)
        labels = labels.to(device)  # (batch_size, )

        with torch.no_grad():  # 只进行前向传播
            outputs = model(inputs)
            if isinstance(outputs, tuple):  # 处理多个输出情况
                outputs = outputs[0]

            if args.model in ['CNN1D', 'SigNet50']:
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
            else:
                l1_regularization = torch.tensor(0., device=device)
                for param in model.parameters():
                    l1_regularization += torch.norm(param, 1)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels) + 0.0001 * l1_regularization

        # 统计损失和准确率
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        signal_num += inputs.size(0)

        epoch_loss = running_loss / signal_num
        epoch_acc = running_corrects.double() / signal_num
        pbar.set_postfix({'Set': 'test', 'Loss': '{:.4f}'.format(epoch_loss), 'Acc': '{:.4f}'.format(epoch_acc)})

    # 计算最终测试损失和准确率
    test_loss = running_loss / dataset_sizes['test']
    test_acc = running_corrects.double() / dataset_sizes['test']
    logging.info('Test Loss: {:.4f} Acc: {:.4f}'.format(test_loss, test_acc))

    # 保存最佳模型
    if test_acc > best_acc:
        best_acc = test_acc
        best_model_wts = copy.deepcopy(model.state_dict())

    time_elapsed = time.time() - since
    logging.info('Testing complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    logging.info('Best Test Acc: {:.4f}'.format(best_acc))

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    return best_acc, model



def arg_parse():
    parser = argparse.ArgumentParser(description='Get Lnear Probe Acc.')
    parser.add_argument('--lr', dest='lr', type=float, help='Learning rate.')
    parser.add_argument('--batch_size', dest='batch_size', type=int, help='Batch size.')
    parser.add_argument('--num_epochs', dest='num_epochs', type=int, help='Number of epochs to train.')
    parser.add_argument('--num_workers', dest='num_workers', type=int, help='Number of workers to load data.')
    parser.add_argument('--dataset', dest='dataset', type=str, help='Dataset: radio128, radio512, radio1024, all_radio128, all_radio512')
    parser.add_argument('--model', dest='model', type=str, help='Model: ResNet56, ResNet8, ResNet8_pruned')
    parser.add_argument('--initialize', dest='initialize', type=str, help='initialize: xavier, random, lecun')
    parser.add_argument('--train_what', dest='train_what', type=str, help='model or pruned_model.')
    parser.add_argument('--PR', dest='PR', type=float, help='Pruning rate.')
    parser.add_argument('--pruned_model', dest='pruned_model', type=str, help='pruned_Model: CNN1D_pruned , ResNet8_pruned, ResNet56_pruned,VTCNN2_pruned')

    parser.add_argument('--pruned_model_weight', dest='pruned_model_weight', type=str, help='load model weight')

    parser.set_defaults(lr=0.001, batch_size=128, num_epochs=10, num_workers=8, dataset='all_radio128', model='ResNet56',pruned_model='ResNet56_pruned',
                        initialize='xavier',PR=0.9,train_what='pruned_model')
    return parser.parse_args()


if __name__ == '__main__':
    prog_args = arg_parse()
    # 确保日志目录存在
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    # 日志文件名
    #LOG_FILE = f"resnet_training_log_{prog_args.pruned_model}_pr{prog_args.PR}.txt"
    LOG_FILE = f"resnet_Layer_{prog_args.pruned_model}_pr{prog_args.PR}_{prog_args.dataset}.txt"
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别
        format="%(asctime)s - %(levelname)s - %(message)s",  # 设置日志格式
        handlers=[
            logging.FileHandler(os.path.join(log_dir, LOG_FILE)),  # 文件输出
            logging.StreamHandler()  # 控制台输出
        ]
    )
    # 测试日志

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch_signal, data_sizes = prepare_data(prog_args,device=device)  # 跳转到prepare_data函数，得到批训练集和批测试集


    # 模型放到GPU上,加载模型
    model = ResNet_pruned(depth=56,PR=prog_args.PR,dataset=prog_args.dataset).to(device)
    #prog_args.pruned_model_weight = f"./pruned_model/{prog_args.pruned_model}_{prog_args.PR}_trained_acc0.5400.pth"
    model.load_state_dict(torch.load(prog_args.pruned_model_weight, weights_only=True), strict=False)
    criterion = nn.CrossEntropyLoss()

    logging.info("*"*100)

    accc, model = test_model(prog_args, batch_signal, data_sizes, model, criterion,device=device)
    logging.info(f" Model Accuracy = {accc}%")

    for param in model.parameters():
        param.requires_grad = False  # 冻结 ResNet1D_pruned 模型参数


    # 评估每个卷积层的特征
    num_layers = 28  # ResNet1D_pruned 共有 6 个 ResidualStack
    probe_results = []



    for i in range(num_layers):
        logging.info(f"Training probe for feature {i}...")

        # 获取每层的 feature_dim（特征维度）
        with torch.no_grad():
            if prog_args.dataset == 'all_radio128':
                sample_input = torch.randn(1,1,2, 128).to(device)
            elif prog_args.dataset == 'all_radio512':
                sample_input = torch.randn(1,1,2, 512).to(device)
            elif prog_args.dataset == 'radio1024':
                sample_input = torch.randn(1,1,2, 1024).to(device)
            _, features = model(sample_input)
            feature_dim = features[i].numel()
            # print(f"feature_dim:{feature_dim}")
        # 定义探针
        probe = LinearProbe(feature_dim, dataset=prog_args.dataset).to(device)

        # 训练探针
        train_lnear_probe(probe, batch_signal['train'], feature_idx=i, device=device,epochs=prog_args.num_epochs,lr=prog_args.lr)

        # 测试探针
        accuracy = test_lnear_probe(probe, batch_signal['test'], feature_idx=i, device=device)

        # 记录结果
        probe_results.append((i, accuracy))

    # 打印所有层的探针测试结果
    logging.info("\n### Final Linear Probe Results ###")
    for layer, acc in probe_results:
        logging.info(f"Layer {layer}: Accuracy = {acc:.2f}%")