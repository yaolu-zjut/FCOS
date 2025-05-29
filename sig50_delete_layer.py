import argparse
import torch.optim as optim
from torch.optim import lr_scheduler
import csv
from model.all_model import *
from train import train_model,prepare_data
from pruning_merge import compute_pruning_statistics
from model.signet import SigNet50,SigNet50_pruned,SigNet26_pruned,SigNet32_pruned,SigNet38_pruned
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

    result_dict.update({
        "model": args.pruned_model,
        "PR": args.PR,
        "acc": pruned_acc,
        "layer": args.rest_layer
    })


    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result_dict.keys())

        # 如果文件不存在，则写入表头
        if not file_exists:
            writer.writeheader()

        # 写入数据
        writer.writerow(result_dict)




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
    parser.add_argument('--rest_layer', dest='rest_layer', type=str, help='44 38 32 ')
    parser.set_defaults(lr=0.001, batch_size=48, num_epochs=80, num_workers=8, dataset='all_radio512', model='SigNet50',pruned_model='SigNet50_pruned',
                        initialize='xavier',PR=0.75,train_what='pruned_model',rest_layer='8',pruned_model_weight='./pruned_model/all_radio128/SigNet50_pruned_0.75_trained_acc0.6219_all_radio128.pth')

    return parser.parse_args()
# layers_to_remove = [
#     'conv1.weight',
#     'layer1.0.conv1.weight', 'layer1.0.conv2.weight', 'layer1.0.conv3.weight',#1
#     'layer1.0.downsample.0.weight',
#     'layer1.1.conv1.weight', 'layer1.1.conv2.weight', 'layer1.1.conv3.weight',#2
#     'layer1.2.conv1.weight', 'layer1.2.conv2.weight', 'layer1.2.conv3.weight',#3
#
#     'layer2.0.conv1.weight', 'layer2.0.conv2.weight', 'layer2.0.conv3.weight',#4
#     'layer2.0.downsample.0.weight',
#     'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',#5
#     'layer2.2.conv1.weight', 'layer2.2.conv2.weight', 'layer2.2.conv3.weight',#6
#     'layer2.3.conv1.weight', 'layer2.3.conv2.weight', 'layer2.3.conv3.weight',#7
#     'layer3.0.conv1.weight', 'layer3.0.conv2.weight', 'layer3.0.conv3.weight',#8
#     'layer3.0.downsample.0.weight',
#     'layer3.1.conv1.weight', 'layer3.1.conv2.weight', 'layer3.1.conv3.weight',#9
#     'layer3.2.conv1.weight', 'layer3.2.conv2.weight', 'layer3.2.conv3.weight',#10
#     'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',#11
#     'layer3.4.conv1.weight', 'layer3.4.conv2.weight', 'layer3.4.conv3.weight',#12
#     'layer3.5.conv1.weight', 'layer3.5.conv2.weight', 'layer3.5.conv3.weight',#13
#     'layer4.0.conv1.weight', 'layer4.0.conv2.weight', 'layer4.0.conv3.weight',#14
#     'layer4.0.downsample.0.weight',
#     'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',#15
#     'layer4.2.conv1.weight', 'layer4.2.conv2.weight', 'layer4.2.conv3.weight',#16
#     'fc.weight'
# ]

if __name__ == '__main__':
    prog_args = arg_parse()
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # model_B = SigNet50_pruned(PR=prog_args.PR, dataset=prog_args.dataset).to(device)
    # 你不需要的层
    if prog_args.dataset == 'all_radio128':
        if prog_args.rest_layer == "8":
            model_B = SigNet26_pruned(PR=prog_args.PR, dataset=prog_args.dataset).to(device)
            if prog_args.PR == 0.75:
                layers_to_remove = ['layer2.0.conv1.weight', 'layer2.0.conv2.weight','layer2.0.conv3.weight',
                                    'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',
                                    'layer2.3.conv1.weight', 'layer2.3.conv2.weight', 'layer2.3.conv3.weight',
                                    'layer3.0.conv1.weight', 'layer3.0.conv2.weight', 'layer3.0.conv3.weight',
                                    'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',
                                    'layer3.4.conv1.weight', 'layer3.4.conv2.weight', 'layer3.4.conv3.weight',
                                    'layer3.5.conv1.weight', 'layer3.5.conv2.weight', 'layer3.5.conv3.weight',
                                    'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',
                                    ]
        elif prog_args.rest_layer == "10":
            model_B = SigNet32_pruned( PR=prog_args.PR,dataset=prog_args.dataset).to(device)
            if prog_args.PR == 0.75:
                layers_to_remove = ['layer2.0.conv1.weight', 'layer2.0.conv2.weight', 'layer2.0.conv3.weight',
                                    'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',
                                    'layer2.3.conv1.weight', 'layer2.3.conv2.weight', 'layer2.3.conv3.weight',
                                    'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',
                                    'layer3.5.conv1.weight', 'layer3.5.conv2.weight', 'layer3.5.conv3.weight',
                                    'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',
                                    ]


        elif prog_args.rest_layer == "12":
            model_B = SigNet38_pruned( PR=prog_args.PR,dataset=prog_args.dataset).to(device)
            if prog_args.PR == 0.75:
                layers_to_remove = ['layer2.0.conv1.weight', 'layer2.0.conv2.weight', 'layer2.0.conv3.weight',
                                    'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',
                                    'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',
                                    'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',
                                    ]
    elif prog_args.dataset == 'all_radio512':
        if prog_args.rest_layer == "8":
            model_B = SigNet26_pruned(PR=prog_args.PR, dataset=prog_args.dataset).to(device)
            if prog_args.PR == 0.75:
                layers_to_remove = ['layer2.0.conv1.weight', 'layer2.0.conv2.weight','layer2.0.conv3.weight',
                                    'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',
                                    'layer2.3.conv1.weight', 'layer2.3.conv2.weight', 'layer2.3.conv3.weight',
                                    'layer3.0.conv1.weight', 'layer3.0.conv2.weight', 'layer3.0.conv3.weight',
                                    'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',
                                    'layer3.4.conv1.weight', 'layer3.4.conv2.weight', 'layer3.4.conv3.weight',
                                    'layer3.5.conv1.weight', 'layer3.5.conv2.weight', 'layer3.5.conv3.weight',
                                    'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',
                                    ]
        elif prog_args.rest_layer == "10":
            model_B = SigNet32_pruned( PR=prog_args.PR,dataset=prog_args.dataset).to(device)
            if prog_args.PR == 0.75:
                layers_to_remove = ['layer2.0.conv1.weight', 'layer2.0.conv2.weight', 'layer2.0.conv3.weight',
                                    'layer2.1.conv1.weight', 'layer2.1.conv2.weight', 'layer2.1.conv3.weight',
                                    'layer2.3.conv1.weight', 'layer2.3.conv2.weight', 'layer2.3.conv3.weight',
                                    'layer3.3.conv1.weight', 'layer3.3.conv2.weight', 'layer3.3.conv3.weight',
                                    'layer3.5.conv1.weight', 'layer3.5.conv2.weight', 'layer3.5.conv3.weight',
                                    'layer4.1.conv1.weight', 'layer4.1.conv2.weight', 'layer4.1.conv3.weight',
                                    ]


    batch_signal, data_sizes,num = prepare_data(prog_args, device=device)  # 跳转到prepare_data函数，得到批训练集和批测试集
    # 模型放到GPU上,加载模型
    model = SigNet50(dataset=prog_args.dataset).to(device)
    #m = ResNet(depth=56,dataset=prog_args.dataset).to(device)
    model_A = SigNet50_pruned(PR=prog_args.PR,dataset=prog_args.dataset).to(device)
    model_B_state_dict = model_B.state_dict()
    # for module_name, module in model.named_modules():
    #     if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
    #         for param_name, _ in module.named_parameters():
    #             if param_name == 'weight':
    #                 full_name = f"{module_name}.{param_name}" if module_name else param_name
    #                 print(full_name)
    # print("*"*100)


    model_A.load_state_dict(torch.load(prog_args.pruned_model_weight, weights_only=True), strict=False)
    checkpoint = model_A.state_dict()
    filtered_dict = {k: checkpoint[k] for k in checkpoint.keys() if
                     k not in layers_to_remove and k in model_B_state_dict}
    # print(filtered_dict.keys())
    model_B_state_dict.update(filtered_dict)
    model_B.load_state_dict(model_B_state_dict, strict=False)

    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model_B.parameters()), lr=prog_args.lr)

    # 学习率衰减
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8)
    acc, model_B,_,_ = train_model(prog_args, batch_signal, data_sizes, model_B, criterion, optimizer_ft,
                                    exp_lr_scheduler, num_epochs=prog_args.num_epochs, device=device)

    torch.save(model_B.state_dict(), f"./pruned_model/{prog_args.dataset}/{prog_args.pruned_model}_res{prog_args.rest_layer}_{prog_args.PR}_acc{acc:.3f}_trained_{prog_args.dataset}.pth")
    pruning_results = compute_pruning_statistics(model, model_B, train_what=prog_args.train_what, device=device,
                                                 input_size=(1, 2, num))

    #write_results_to_csv("sig50_layer_results_512.csv", pruning_results, prog_args, acc)
    if prog_args.dataset == "all_radio512":
        write_results_to_csv("pruning_layer_sig50_dataset512.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "all_radio128":
        write_results_to_csv("pruning_layer_sig50_dataset128.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "radio1024":
        write_results_to_csv("pruning_layer_sig50_dataset1024.csv", pruning_results, prog_args, acc)