import argparse
import torch.optim as optim
from torch.optim import lr_scheduler
import csv
from model.all_model import *
from train import train_model,prepare_data
from pruning_merge import compute_pruning_statistics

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
        "layer": args.rest_layer,
        "fusion_cata": args.adv,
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
    parser.add_argument('--adv', dest='adv', type=str, help='load model weight')

    parser.add_argument('--pruned_model_weight', dest='pruned_model_weight', type=str, help='load model weight')
    parser.add_argument('--rest_layer', dest='rest_layer', type=str, help='3 or 4')
    parser.set_defaults(lr=0.001, batch_size=128, num_epochs=80, num_workers=8, dataset='all_radio128', model='CNN1D',pruned_model='CNN1D_pruned',
                        initialize='xavier',PR=0.8,train_what='pruned_model')
    return parser.parse_args()

if __name__ == '__main__':
    prog_args = arg_parse()

    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    batch_signal, data_sizes,num = prepare_data(prog_args, device=device)  # 跳转到prepare_data函数，得到批训练集和批测试集
    # 模型放到GPU上,加载模型
    model = ResNet1D(dataset=prog_args.dataset).to(device)
    model_A = ResNet1D_pruned(PR=prog_args.PR,dataset=prog_args.dataset).to(device)
    if prog_args.rest_layer == '4':
        model_B = ResNet1D_pruned_4cov(PR=prog_args.PR,dataset=prog_args.dataset).to(device)
    elif prog_args.rest_layer == '3':
        model_B = ResNet1D_pruned_3cov(PR=prog_args.PR, dataset=prog_args.dataset).to(device)
    elif prog_args.rest_layer == '5':
        model_B = ResNet1D_pruned_5cov(PR=prog_args.PR, dataset=prog_args.dataset).to(device)

    model_B_state_dict = model_B.state_dict()


    model_A.load_state_dict(torch.load(prog_args.pruned_model_weight, weights_only=True), strict=False)
    checkpoint = model_A.state_dict()


    conv_layers_A = [k for k in checkpoint.keys() if "conv" in k]  # 获取所有卷积层
    if prog_args.rest_layer == "3":
        selected_layers = conv_layers_A[:15]
    elif prog_args.rest_layer == "4":
        selected_layers = conv_layers_A[:20]
    elif prog_args.rest_layer == "5":
        selected_layers = [conv_layers_A[i] for i in list(range(0, 21)) + list(range(25, 30))]

    # #过滤出匹配的参数
    filtered_dict = {k: checkpoint[k] for k in selected_layers if k in model_B_state_dict}
    model_B_state_dict.update(filtered_dict)
    model_B.load_state_dict(model_B_state_dict, strict=False)

    criterion = nn.CrossEntropyLoss()
    # 选择初始化方式：xavier, random, lecun
    optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model_B.parameters()), lr=prog_args.lr)

    # 学习率衰减
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=10, gamma=0.8)
    acc, model_B,_,_ = train_model(prog_args, batch_signal, data_sizes, model_B, criterion, optimizer_ft,
                                    exp_lr_scheduler, num_epochs=prog_args.num_epochs, device=device)

    torch.save(model_B.state_dict(), f"./pruned_model/{prog_args.dataset}/{prog_args.pruned_model}_cov{prog_args.rest_layer}_{prog_args.PR}_trained_acc{acc:.3f}_{prog_args.adv}.pth")
    pruning_results = compute_pruning_statistics(model, model_B, train_what=prog_args.train_what, device=device,
                                                 input_size=(1, 2, num))

    if prog_args.dataset == "all_radio512":
        write_results_to_csv("pruning_layer_CNN1D_dataset512.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "all_radio128":
        write_results_to_csv("pruning_layer_CNN1D_dataset128.csv", pruning_results, prog_args, acc)
    elif prog_args.dataset == "radio1024":
        write_results_to_csv("pruning_layer_CNN1D_dataset1024.csv", pruning_results, prog_args, acc)