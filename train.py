import argparse
import numpy as np
import time
import csv
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from pruning_merge import initial_model
import torch.nn.init as init
from pruning_merge import compute_pruning_statistics

# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "5"
'''
# setup up:
python train.py
'''

def train_model(args, batch_signal, dataset_sizes, model, criterion, optimizer, scheduler, num_epochs,device):
    since = time.time()  # 开始训练的时间
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    #每一轮训练和测试的精度记录
    train_acc_list = []
    test_acc_list = []
    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)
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
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                    else:
                        l1_regularization = torch.tensor(0.).to(device)
                        for param in model.parameters():
                            l1_regularization += torch.norm(param, 1)
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels) + 0.0001 * l1_regularization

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
                # print('\r{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc), end=' ')
            if phase == 'train':
                scheduler.step()
            # 显示该轮的loss和精度
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

            # 保存精度到列表
            if phase == 'train':
                train_acc_list.append(epoch_acc.item())
            else:
                test_acc_list.append(epoch_acc.item())
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
            # 保存当前的训练集精度、测试集精度和最高测试集精度
            'train'
        # 保存测试精度最高时的模型参数
        # if not os.path.exists('./pretrained_signal/result'):
        #     os.mkdir('./pretrained_signal/result')
        # torch.save(best_model_wts, "./pretrained_signal/result/{}_{}_best_lr={}_{}.pth".format(args.dataset, args.model, args.lr, args.initialize))
        # print('Best test Acc: {:4f}'.format(best_acc))

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Best test Acc: {:4f}'.format(best_acc))

    # load best model weights
    model.load_state_dict(best_model_wts)
    return best_acc,model,train_acc_list,test_acc_list


# def prepare_data(args,device):
#     # 导入数据集
#     if args.dataset == 'radio128':
#         train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio128/radio128NormTrainX.npy')
#         train_label_path = '/public/ly/zyt/xianyu/dataset/radio128/radio128NormTrainSnrY.npy'  # 训练集标签
#         test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio128/radio128NormTestX.npy')
#         test_label_path = '/public/ly/zyt/xianyu/dataset/radio128/radio128NormTestSnrY.npy'  # 训练集标签
#     elif args.dataset == 'all_radio128b':
#         train_file = "/public/mount_data/data/yaolu/signal_group/mtf/_10b_weight_avg/dataset/train.dat"
#         test_file = "/public/mount_data/data/yaolu/signal_group/mtf/_10b_weight_avg/dataset/test.dat"
#     elif args.dataset == 'radio512':
#         train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio512/radio512NormTrainX.npy')
#         train_label_path = '/public/ly/zyt/xianyu/dataset/radio512/radio512NormTrainSnrY.npy'  # 训练集标签
#         test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio512/radio512NormTestX.npy')
#         test_label_path = '/public/ly/zyt/xianyu/dataset/radio512/radio512NormTestSnrY.npy'  # 训练集标签
#     elif args.dataset == 'radio1024':
#         train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTrainX.npy')
#         train_label_path = '/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTrainSnrY.npy'  # 训练集标签
#         test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTestX.npy')
#         test_label_path = '/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTestSnrY.npy'  # 训练集标签
#     elif args.dataset == 'all_radio128':
#         train_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTrainX.npy')
#         train_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTrainSnrY.npy'  # 训练集标签
#         test_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTestX.npy')
#         test_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTestSnrY.npy'  # 训练集标签
#     elif args.dataset == 'all_radio512':
#         train_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTrainX.npy')
#         train_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTrainSnrY.npy'  # 训练集标签
#         test_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTestX.npy')
#         test_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTestSnrY.npy'  # 训练集标签
#
#
#     if args.dataset in ['radio128', 'radio512', 'radio1024']:
#         train_label = np.load(train_label_path)[:, 0] # 得到0到11的类标签数据
#         test_label = np.load(test_label_path)[:, 0]  # 得到0到11的类标签数据
#     elif args.dataset in ['all_radio128', 'all_radio512']:
#         train_label = np.load(train_label_path)[1]  # 得到0到11的类标签数据
#         test_label = np.load(test_label_path)[1]  # 得到0到11的类标签数据
#     if args.dataset in ['radio128', 'radio512', 'radio1024','all_radio128', 'all_radio512']:
#         train_label = torch.from_numpy(train_label)
#         train_label = train_label.type(torch.LongTensor)
#         test_label = torch.from_numpy(test_label)
#         test_label = test_label.type(torch.LongTensor)
#
#         data_sizes = {'train': len(train_label), 'test': len(test_label)}
#     # print(args.model)
#     if args.model in ['CNN1D','CNN1D_cfg'] and args.dataset in ['radio128', 'radio512', 'radio1024']:
#         train_2 = torch.from_numpy(train_2).permute(0, 2, 1)  # [312000, 2, 128] 转为[N, Channel, Length]
#         train_2 = train_2.type(torch.FloatTensor)
#         test_2 = torch.from_numpy(test_2).permute(0, 2, 1)  # [156000, 2, 128]
#         test_2 = test_2.type(torch.FloatTensor)
#
#     elif args.model in ['ResNet56', 'ResNet8']:
#         train_2 = torch.from_numpy(train_2)
#         train_2 = train_2.permute(0, 2, 1)
#         train_2 = torch.unsqueeze(train_2, dim=1)
#         train_2 = train_2.type(torch.FloatTensor)
#         test_2 = torch.from_numpy(test_2)
#         test_2 = test_2.permute(0, 2, 1)  # 交换位置
#         test_2 = torch.unsqueeze(test_2, dim=1)  # 增加一个维度
#         test_2 = test_2.type(torch.FloatTensor)
#
#
#     # # 训练集标签类别数
#     # train_num_classes = len(torch.unique(train_label))
#     # print("Number of classes in train_label:", train_num_classes)
#     # # 测试集标签类别数
#     # test_num_classes = len(torch.unique(test_label))
#     # print("Number of classes in test_label:", test_num_classes)
#     # print(train_2.shape, train_label.shape, test_2.shape, test_label.shape)
#
#     if args.dataset == 'all_radio128b':
#         train_signal = SignalDataset(train_file)
#         test_signal = SignalDataset(test_file)
#         data_sizes = {'train': train_signal.__len__(), 'test': test_signal.__len__()}
#     else:
#         # 把数据放在数据库中
#         train_signal = torch.utils.data.TensorDataset(train_2, train_label)
#         test_signal = torch.utils.data.TensorDataset(test_2, test_label)
#     # 将训练集和测试集分批
#     batch_signal = {'train': torch.utils.data.DataLoader(dataset=train_signal, batch_size=args.batch_size,
#                                                          shuffle=True, num_workers=args.num_workers),
#                     'test': torch.utils.data.DataLoader(dataset=test_signal, batch_size=args.batch_size,
#                                                         shuffle=False, num_workers=args.num_workers)}
#
#     return batch_signal, data_sizes
def prepare_data(args,device):
    # 导入数据集
    if args.dataset == 'radio128':
        train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio128/radio128NormTrainX.npy')
        train_label_path = '/public/ly/zyt/xianyu/dataset/radio128/radio128NormTrainSnrY.npy'  # 训练集标签
        test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio128/radio128NormTestX.npy')
        test_label_path = '/public/ly/zyt/xianyu/dataset/radio128/radio128NormTestSnrY.npy'  # 训练集标签
    elif args.dataset == 'radio512':
        train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio512/radio512NormTrainX.npy')
        train_label_path = '/public/ly/zyt/xianyu/dataset/radio512/radio512NormTrainSnrY.npy'  # 训练集标签
        test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio512/radio512NormTestX.npy')
        test_label_path = '/public/ly/zyt/xianyu/dataset/radio512/radio512NormTestSnrY.npy'  # 训练集标签
    elif args.dataset == 'radio1024':
        train_2 = np.load('/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTrainX.npy')
        train_label_path = '/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTrainSnrY.npy'  # 训练集标签
        test_2 = np.load('/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTestX.npy')
        test_label_path = '/public/ly/zyt/xianyu/dataset/radio1024/radio1024NormTestSnrY.npy'  # 训练集标签
        num = 1024
    elif args.dataset == 'all_radio128':
        train_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTrainX.npy')
        train_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTrainSnrY.npy'  # 训练集标签
        test_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTestX.npy')
        test_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio128/radio128NormTestSnrY.npy'  # 训练集标签
        num=128
    elif args.dataset == 'all_radio512':
        train_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTrainX.npy')
        train_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTrainSnrY.npy'  # 训练集标签
        test_2 = np.load('/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTestX.npy')
        test_label_path = '/public/ly/zyt/xianyu/dataset/alldb/radio512/radio512NormTestSnrY.npy'  # 训练集标签
        num = 512


    if args.dataset in ['radio128', 'radio512', 'radio1024']:
        train_label = np.load(train_label_path)[:, 0]  # 得到0到11的类标签数据
        test_label = np.load(test_label_path)[:, 0]  # 得到0到11的类标签数据
    elif args.dataset in ['all_radio128', 'all_radio512']:
        train_label = np.load(train_label_path)[1]  # 得到0到11的类标签数据
        test_label = np.load(test_label_path)[1]  # 得到0到11的类标签数据
    train_label = torch.from_numpy(train_label)
    train_label = train_label.type(torch.LongTensor)
    test_label = torch.from_numpy(test_label)
    test_label = test_label.type(torch.LongTensor)

    data_sizes = {'train': len(train_label), 'test': len(test_label)}

    if args.model == 'CNN1D' or args.model == 'SigNet50':
        train_2 = torch.from_numpy(train_2).permute(0, 2, 1)  # [312000, 2, 128] 转为[N, Channel, Length]
        train_2 = train_2.type(torch.FloatTensor)
        test_2 = torch.from_numpy(test_2).permute(0, 2, 1)  # [156000, 2, 128]
        test_2 = test_2.type(torch.FloatTensor)

    else:
        train_2 = torch.from_numpy(train_2)
        train_2 = train_2.permute(0, 2, 1)
        train_2 = torch.unsqueeze(train_2, dim=1)
        train_2 = train_2.type(torch.FloatTensor)
        test_2 = torch.from_numpy(test_2)
        test_2 = test_2.permute(0, 2, 1)  # 交换位置
        test_2 = torch.unsqueeze(test_2, dim=1)  # 增加一个维度
        test_2 = test_2.type(torch.FloatTensor)

    # 训练集标签类别数
    train_num_classes = len(torch.unique(train_label))
    print("Number of classes in train_label:", train_num_classes)
    # 测试集标签类别数
    test_num_classes = len(torch.unique(test_label))
    print("Number of classes in test_label:", test_num_classes)
    print(train_2.shape, train_label.shape, test_2.shape, test_label.shape)
    # 把数据放在数据库中
    train_signal = torch.utils.data.TensorDataset(train_2, train_label)
    test_signal = torch.utils.data.TensorDataset(test_2, test_label)
    # 将训练集和测试集分批
    batch_signal = {'train': torch.utils.data.DataLoader(dataset=train_signal, batch_size=args.batch_size,
                                                         shuffle=True, num_workers=args.num_workers),
                    'test': torch.utils.data.DataLoader(dataset=test_signal, batch_size=args.batch_size,
                                                        shuffle=False, num_workers=args.num_workers)}

    return batch_signal, data_sizes,num

def write_results_to_csv(csv_path, result_dict, args,pruned_acc):
    """
    将剪枝统计信息和额外参数写入 CSV 文件。

    参数:
        csv_path (str): CSV 文件路径
        result_dict (dict): 剪枝统计数据
        args: 额外的实验参数（如模型名称等）
    """
    file_exists = False
    try:
        with open(csv_path, 'r') as f:
            file_exists = True
    except FileNotFoundError:
        pass

    # 添加 args 相关信息
    if args.train_what == "model":
        result_dict.update({
            "model": args.model,
            "PR": 0,
            "acc": pruned_acc
            # "dataset": args.dataset,
            # "num_epochs": args.num_epochs,
            # "lr": args.lr,
            # "batch_size": args.batch_size
        })
    elif args.train_what == "pruned_model":
        result_dict.update({
            "model": args.pruned_model,
            "PR": args.PR,
            "acc": pruned_acc,
            "fusion":args.adv
            # "dataset": args.dataset,
            # "num_epochs": args.num_epochs,
            # "lr": args.lr,
            # "batch_size": args.batch_size
        })
    elif args.train_what == "pruned_layer_model":
        result_dict.update({
            "model": args.pruned_model,
            "PR": args.PR,
            "acc": pruned_acc,
            "layer":4
        })



    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result_dict.keys())

        # 如果文件不存在，则写入表头
        if not file_exists:
            writer.writeheader()

        # 写入数据
        writer.writerow(result_dict)

# 定义初始化函数
def initialize_weights(model, init_type=None):
    """
    初始化模型权重
    :param model: 要初始化的模型
    :param init_type: 初始化类型，"xavier", "random", 或 "lecun"
    """
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear, torch.nn.Conv1d)):  # 适用于 Conv2d 和 Linear 层
            if init_type == "xavier":
                init.xavier_uniform_(m.weight)
            elif init_type == "random":
                init.uniform_(m.weight, a=-0.1, b=0.1)  # 使用均匀分布随机初始化
            elif init_type == "lecun":
                init.kaiming_uniform_(m.weight, a=1, mode='fan_in', nonlinearity='linear')

            if m.bias is not None:
                init.constant_(m.bias, 0)  # 偏置初始化为 0

def arg_parse():
    parser = argparse.ArgumentParser(description='Signal_diagonal_matrix_CNN arguments.')
    parser.add_argument('--lr', dest='lr', type=float, help='Learning rate.')
    parser.add_argument('--batch_size', dest='batch_size', type=int, help='Batch size.')
    parser.add_argument('--num_epochs', dest='num_epochs', type=int, help='Number of epochs to train.')
    parser.add_argument('--num_workers', dest='num_workers', type=int, help='Number of workers to load data.')
    parser.add_argument('--dataset', dest='dataset', type=str, help='Dataset: radio128, radio512, radio1024, all_radio128,all_radio128b, all_radio512')
    parser.add_argument('--model', dest='model', type=str, help='Model: ResNet56, ResNet8, ResNet8_pruned')
    parser.add_argument('--initialize', dest='initialize', type=str, help='initialize: xavier, random, lecun')
    parser.add_argument('--train_what', dest='train_what', type=str, help='model or pruned_model.')
    parser.add_argument('--PR', dest='PR', type=float, help='Pruning rate.')
    parser.add_argument('--pruned_model', dest='pruned_model', type=str, help='pruned_Model: CNN1D_pruned , ResNet8_pruned, ResNet56_pruned,VTCNN2_pruned')

    parser.add_argument('--pruned_model_weight', dest='pruned_model_weight', type=str, help='load model weight')
    parser.add_argument('--adv', dest='adv', type=str, help='load model weight')
    parser.set_defaults(lr=0.001, batch_size=128, num_epochs=1, num_workers=2, dataset='all_radio128', model='SigNet50',pruned_model='SigNet50_pruned',
                        initialize='xavier',PR=0.5,train_what='model',adv='normal')
    return parser.parse_args()


def main():
    prog_args = arg_parse()
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    batch_signal, data_sizes,num = prepare_data(prog_args,device=device)  # 跳转到prepare_data函数，得到批训练集和批测试集

    # 模型放到GPU上
    # model,pruned_model =initial_model()
    model,pruned_model =initial_model(model=prog_args.model, pruned_model=prog_args.pruned_model, PR=prog_args.PR, dataset=prog_args.dataset,device=device)


    # 交叉熵损失函数
    criterion = nn.CrossEntropyLoss()
    # 优化器
    # optimizer_ft = optim.SGD([{"params": model_ft.parameters()}, {"params": filter_all}, {"params": bias_all}],
    #                          lr=prog_args.lr, momentum=0.9)

    # 训练模型
    if prog_args.train_what == 'model':
        print(f"using  model")
        initialize_weights(model, init_type=prog_args.initialize)  # 使用 Xavier 初始化
        # initialize_weights(model_ft, init_type="he")   # 使用 He 初始化
        # initialize_weights(model_ft, init_type="lecun") # 使用 LeCun 初始化
        # 选择初始化方式：xavier, random, lecun
        optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=prog_args.lr)
        # 学习率衰减
        exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8)
        acc,model,_,_=train_model(prog_args, batch_signal, data_sizes, model, criterion, optimizer_ft,
                    exp_lr_scheduler, num_epochs=prog_args.num_epochs,device=device)
        torch.save(model.state_dict(),f"./pretrained_signal/result/{prog_args.model}_{prog_args.dataset}.pth")

    elif prog_args.train_what == 'pruned_model':
        print(f"using  pruned_model")
        prog_args.pruned_model_weight = f"./pruned_model/{prog_args.dataset}/{prog_args.pruned_model}_pr{prog_args.PR}_{prog_args.dataset}_{prog_args.adv}.pth"
        pruned_model.load_state_dict(torch.load( prog_args.pruned_model_weight ,weights_only=True),strict=False)
        # 选择初始化方式：xavier, random, lecun
        optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, pruned_model.parameters()), lr=prog_args.lr)
        # 学习率衰减
        exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8)
        acc,pruned_model,_,_=train_model(prog_args, batch_signal, data_sizes, pruned_model, criterion, optimizer_ft,
                    exp_lr_scheduler, num_epochs=prog_args.num_epochs,device=device)

        torch.save(pruned_model.state_dict(), f"./pruned_model/{prog_args.dataset}/{prog_args.pruned_model}_{prog_args.PR}_trained_acc{acc:.4f}_{prog_args.dataset}_{prog_args.adv}.pth")

    print(prog_args.model)

    if prog_args.model == "VTCNN2":
        pruning_results = compute_pruning_statistics(model, pruned_model, train_what=prog_args.train_what,device=device,input_size=(1, 1, 2, num))
    elif prog_args.model == "ResNet8":
        pruning_results = compute_pruning_statistics(model, pruned_model, train_what=prog_args.train_what,device=device, input_size=(1, 1, 2, num))
    elif prog_args.model == "CNN1D":
        pruning_results = compute_pruning_statistics(model, pruned_model, train_what=prog_args.train_what,device=device,input_size=(1,2, num))
    elif prog_args.model == "SigNet50":
        pruning_results = compute_pruning_statistics(model, pruned_model, train_what=prog_args.train_what,device=device,input_size=(1,2, num))
    elif prog_args.model == "ResNet56":
        pruning_results = compute_pruning_statistics(model, pruned_model, train_what=prog_args.train_what,device=device, input_size=(1, 1, 2, num))
    #数据保存
    if prog_args.dataset == "all_radio512":
        if prog_args.model == "CNN1D":
            write_results_to_csv("pruning_results_CNN1D_dataset512.csv", pruning_results, prog_args,acc)
        elif prog_args.model == "ResNet56":
            write_results_to_csv("pruning_results_resnet56_dataset512.csv", pruning_results, prog_args, acc)
        elif prog_args.model == "SigNet50":
            write_results_to_csv("pruning_results_SigNet50_dataset512.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "all_radio128":
        if prog_args.model == "CNN1D":
            write_results_to_csv("pruning_results_CNN1D_dataset128.csv", pruning_results, prog_args, acc)
        elif prog_args.model == "ResNet56":
            write_results_to_csv("pruning_results_resnet56_dataset128.csv", pruning_results, prog_args, acc)
        elif prog_args.model == "SigNet50":
            write_results_to_csv("pruning_results_SigNet50_dataset128.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "radio1024":
        if prog_args.model == "CNN1D":
            write_results_to_csv("pruning_results_CNN1D_dataset1024.csv", pruning_results, prog_args, acc)
        elif prog_args.model == "ResNet56":
            write_results_to_csv("pruning_results_resnet56_dataset1024.csv", pruning_results, prog_args, acc)
if __name__ == '__main__':
    main()
