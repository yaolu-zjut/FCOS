import torch.nn.functional as F
from train import train_model,prepare_data
import argparse
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import logging
import os
from logging.handlers import RotatingFileHandler

class ResNet1D_lnear_probe(nn.Module):
    def __init__(self, PR=0.5,dataset='128a'):
        super(ResNet1D_lnear_probe, self).__init__()
        self.conv1 = ResidualStack_pruned(1, kernel_size=(2, 3), pool_size=(2, 2),PR=PR, first=True)
        self.conv2 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv3 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv4 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv5 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        self.conv6 = ResidualStack_pruned(int(32*(1-PR)), kernel_size=3, pool_size=2,PR=PR)
        if dataset == '128a':
            num_classes = 11
            self.dense = nn.Linear(2*int(32*(1-PR)), 128)
        elif dataset == '128b':
            num_classes = 10
            self.dense = nn.Linear(64, 128)
        elif dataset == '128b_modsplit':
            num_classes = 5
            self.dense = nn.Linear(64, 128)

        elif dataset == '512':
            num_classes = 12
            self.dense = nn.Linear(256, 128)
        elif dataset == '1024':
            num_classes = 24
            self.dense = nn.Linear(512, 128)
        elif dataset == '3040':
            num_classes = 106
            self.dense = nn.Linear(1504, 128)
        self.drop = nn.Dropout(p=0.3)
        self.classfier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(dim=1)  # 添加 channel 维度
        features = []  # 用于存储每层的输出

        x = self.conv1(x).squeeze(dim=2)
        features.append(x)
        x = self.conv2(x)
        features.append(x)
        x = self.conv3(x)
        features.append(x)

        x = self.conv4(x)
        features.append(x)

        x = self.conv5(x)
        features.append(x)

        x = self.conv6(x).view(x.size(0), -1)
        features.append(x)

        x = self.classfier(self.drop(self.dense(x)))
        features.append(x)
        return x, features  # 返回最终分类结果和每一层的特征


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

class LinearProbe(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super(LinearProbe, self).__init__()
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

    parser.set_defaults(lr=0.001, batch_size=128, num_epochs=80, num_workers=8, dataset='all_radio128', model='CNN1D',pruned_model='CNN1D_pruned',
                        initialize='xavier',PR=0.8,train_what='pruned_model')
    return parser.parse_args()


if __name__ == '__main__':
    prog_args = arg_parse()
    # 确保日志目录存在
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    # 日志文件名
    LOG_FILE = f"training_log_{prog_args.pruned_model}_pr{prog_args.PR}.txt"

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
    model = ResNet1D_lnear_probe(PR=prog_args.PR).to(device)
    #prog_args.pruned_model_weight = f"./pruned_model/{prog_args.pruned_model}_{prog_args.PR}_trained_acc0.5400.pth"
    model.load_state_dict(torch.load(prog_args.pruned_model_weight, weights_only=True), strict=False)



    # for name, module in model.named_modules():
    #     name = name.replace('module.', '')
    #     if isinstance(module, (nn.Conv2d, nn.Conv1d)):
    #         logging.info(name)
    #         weight = module.weight.data
    #         logging.info(weight.shape)

            # logging.info(weight.shape, pruned_weight.shape)

    criterion = nn.CrossEntropyLoss()
    # 选择初始化方式：xavier, random, lecun
    # optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=prog_args.lr)

    # # 学习率衰减
    # exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8)
    # acc, model = train_model(prog_args, batch_signal, data_sizes, model, criterion, optimizer_ft,
    #                                 exp_lr_scheduler, num_epochs=prog_args.num_epochs, device=device)
    #
    # torch.save(model.state_dict(), f"./pruned_model/{prog_args.pruned_model}_{prog_args.PR}_trained_acc{acc:.3f}.pth")



    logging.info("*"*100)
    accc, model = test_model(prog_args, batch_signal, data_sizes, model, criterion,device=device)

    logging.info(f" Model Accuracy = {accc}%")

    for param in model.parameters():
        param.requires_grad = False  # 冻结 ResNet1D_pruned 模型参数


    # 评估每个卷积层的特征
    num_layers = 7  # ResNet1D_pruned 共有 6 个 ResidualStack
    probe_results = []



    for i in range(num_layers):
        logging.info(f"Training probe for feature {i}...")

        # 获取每层的 feature_dim（特征维度）
        with torch.no_grad():
            sample_input = torch.randn(1,2, 128).to(device)
            _, features = model(sample_input)
            feature_dim = features[i].numel()

        # 定义探针
        probe = LinearProbe(feature_dim, num_classes=11).to(device)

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