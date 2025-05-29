import argparse
from model.all_model import *
from cka import *
from scipy.cluster.hierarchy import linkage, fcluster
import numpy as np
import torch
from thop import profile, clever_format
from model.signet import *
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "5"
def hierarchical_clustering(similarity_matrix, n_clusters=3):
    """
    使用层次聚类将数据分组，并确保最终的簇数量等于目标簇数。

    参数:
    - similarity_matrix: 二维相似度矩阵，形状为 (n_samples, n_samples)
    - n_clusters: 目标簇的数量
    返回:
    - cluster_labels: 每个样本所属的簇标签
    """
    # 确保相似度矩阵是二维的
    assert len(similarity_matrix.shape) == 2, "相似度矩阵必须是二维的。"
    n_samples = similarity_matrix.shape[0]
    assert similarity_matrix.shape[1] == n_samples, "相似度矩阵必须是正方形。"

    # 将相似度矩阵转换为距离矩阵
    distance_matrix = 1 - similarity_matrix  # 假设相似度取值范围在 [0, 1]

    # 计算层次聚类
    Z = linkage(distance_matrix, method='average')  # 使用平均链接法

    # 分配簇标签
    cluster_labels = fcluster(Z, t=n_clusters, criterion='maxclust')

    # 检查簇数量是否小于目标簇数
    unique_clusters = len(set(cluster_labels))
    if unique_clusters < n_clusters:
        # 如果簇数量小于目标簇数，强制拆分最大的簇
        # 找到每个簇的大小
        cluster_sizes = {}
        for label in cluster_labels:
            cluster_sizes[label] = cluster_sizes.get(label, 0) + 1

        # 找到最大的簇
        largest_cluster_label = max(cluster_sizes.keys(), key=lambda x: cluster_sizes[x])
        # 找到属于该簇的样本索引
        indices = np.where(cluster_labels == largest_cluster_label)[0]

        # 将该簇中的每个样本分配一个新的唯一簇标签
        new_labels = range(max(cluster_labels) + 1, int(n_clusters-unique_clusters+max(cluster_labels)+1))
        #print(new_labels)
        cluster_labels[indices[:-(int(len(indices)-len(new_labels)))]] = new_labels

    #print(f"cluster_labels: {cluster_labels}")
    return cluster_labels
def get_layer_weight(model, layer_name):
    """
    获取模型中指定层的权重。

    参数:
    - model: PyTorch模型对象
    - layer_name: 层的名称（例如 'conv0_0.conv1'）

    返回:
    - weights: 指定层的权重张量
    """
    layer = model
    # 根据层名逐步访问子模块
    for name in layer_name.split('.'):
        layer = getattr(layer, name)
    # 获取权重张量
    weights = layer.weight.data
    return weights


def get_layer(model, layer_name):
    """
    根据层名称获取模型中的层。

    参数:
    - model: PyTorch模型对象
    - layer_name: 层的名称（例如 'conv0_0.conv1'）

    返回:
    - layer: 相应的层模块或 None
    """
    try:
        layer = model
        for name in layer_name.split('.'):
            layer = getattr(layer, name)
        return layer
    except AttributeError:
        return None


def merge_weights_by_cluster(cluster_labels, weights, flag):
    """
    根据簇标签合并权重。

    参数:
    - cluster_labels: ndarray，形状为 (num_channels,)，表示每个通道的簇标签
    - weights: ndarray或Tensor，形状为 (num_channels, ...)，表示权重张量

    返回:
    - merged_weights: List[Tensor]，每个簇的合并权重
    - cluster_channel_indices: List[List[int]]，每个簇对应的通道索引
    """
    # 确保 cluster_labels 和 weights 的通道数一致
    if flag == 0:
        assert len(cluster_labels) == weights.shape[0], "簇标签和权重的通道数不一致"
    elif flag == 1:
        assert len(cluster_labels) == weights.shape[1], "簇标签和权重的通道数不一致"

    # 获取所有唯一的簇标签
    unique_labels = np.unique(cluster_labels)
    merged_weights = []
    cluster_channel_indices = []
    # 遍历每个簇标签
    # print(cluster_labels)
    for label in unique_labels:
        # 获取属于当前簇的通道索引
        indices = np.where(cluster_labels == label)[0].tolist()
        cluster_channel_indices.append(indices)
        # print(111, label)

        # 获取当前簇的权重
        if flag == 0:
            cluster_weights = weights[indices]
            # 合并权重（这里简单取平均）
            merged_weight = cluster_weights.mean(axis=0)
            merged_weights.append(merged_weight)
        elif flag == 1:
            # print(weights.shape, weights[:, indices].shape, indices)
            cluster_weights = weights[:, indices]
            merged_weight = cluster_weights.mean(axis=1)
            merged_weights.append(merged_weight)

    if flag == 0:
        merged_weights = torch.stack(merged_weights, dim=0)
    elif flag == 1:
        merged_weights = torch.stack(merged_weights, dim=1)
    return merged_weights, cluster_channel_indices




def merge_and_update_weights(model, pruned_model,PR=0.5,first_conv_encountered=False):
    """
    合并并更新卷积层的权重

    参数：
    model: 原始模型
    pruned_model: 剪枝后的模型
    get_layer_weight: 获取剪枝模型对应层权重的函数
    cosine_similarity: 计算余弦相似度的函数
    hierarchical_clustering: 进行层次聚类的函数
    merge_weights_by_cluster: 根据聚类结果合并权重的函数
    """
    for name, module in model.named_modules():
        name = name.replace('module.', '')

        if isinstance(module, (nn.Conv2d, nn.Conv1d)):

            # print(name)
            weight = module.weight.data
            # print(weight.shape)
            pruned_weight = get_layer_weight(pruned_model, name)
            # print(pruned_weight)

            # print(weight.shape, pruned_weight.shape)
            if isinstance(module, nn.Conv2d):
                a, b, height, width = weight.shape[0], weight.shape[1], weight.shape[2], weight.shape[3]
                a1, b1, height1, width1 = pruned_weight.shape[0], pruned_weight.shape[1], pruned_weight.shape[2], \
                    pruned_weight.shape[3]
            elif isinstance(module, nn.Conv1d):
                a, b, width = weight.shape[0], weight.shape[1], weight.shape[2]
                a1, b1, width1 = pruned_weight.shape[0], pruned_weight.shape[1], pruned_weight.shape[2]
            # print('original model:', a, b, height, width)
            # print('pruned model:', a1, b1, height1, width1)

            # 进来第一层跳出
            if not first_conv_encountered:
                # 跳过第一个卷积层
                first_conv_encountered = True
                continue
            if a != a1 and b == b1:

                sim_matrix = torch.zeros((a, a)) + torch.eye(a)
                reshape_weight = weight.reshape(a, -1)
                # print(reshape_weight.shape)
                for i in range(a):
                    for j in range(a):
                        if i > j:
                            # sim = linear_CKA(reshape_feat[i], reshape_feat[j])
                            # sim = unbias_CKA(reshape_feat[i], reshape_feat[j])
                            sim = cosine_similarity(reshape_weight[i].unsqueeze(dim=0),
                                                    reshape_weight[j].unsqueeze(dim=0))
                            sim_matrix[i, j] = sim_matrix[j, i] = sim

                cluster_labels = hierarchical_clustering(sim_matrix, n_clusters=int(a *(1-PR)))
                cluster_idx = [i for i in range(a)]
                # print("Cluster Labels:", cluster_labels, cluster_idx)
                merged_weights, cluster_channel_indices = merge_weights_by_cluster(cluster_labels, weight, flag=0)
                for pruned_name, pruned_module in pruned_model.named_modules():
                    pruned_name = pruned_name.replace('module.', '')

                    if isinstance(pruned_module, (nn.Conv2d, nn.Conv1d)):
                        if pruned_name == name:
                            print(pruned_name, name, merged_weights.shape, pruned_module.weight.data.shape)
                            pruned_module.weight.data = merged_weights

                print('*' * 100)
            elif a != a1 and b != b1:

                sim_matrix = torch.zeros((a, a)) + torch.eye(a)
                reshape_weight_a = weight.reshape(a, -1)
                # print(reshape_weight.shape)
                for i in range(a):
                    for j in range(a):
                        if i > j:
                            # sim = linear_CKA(reshape_feat[i], reshape_feat[j])
                            #sim_a = linear_CKA(reshape_weight_a[i].unsqueeze(0), reshape_weight_a[j].unsqueeze(0))

                            # sim = unbias_CKA(reshape_feat[i], reshape_feat[j])
                            sim_a = cosine_similarity(reshape_weight_a[i].unsqueeze(dim=0),
                                                      reshape_weight_a[j].unsqueeze(dim=0))
                            sim_matrix[i, j] = sim_matrix[j, i] = sim_a

                cluster_labels_a = hierarchical_clustering(sim_matrix, n_clusters=int(a *(1-PR)))
                cluster_idx_a = [i for i in range(a)]
                # print("Cluster Labels:", cluster_labels, cluster_idx)
                merged_weights_a, cluster_channel_indices_a = merge_weights_by_cluster(cluster_labels_a, weight, flag=0)
                # print(f'merged_weights_a:{merged_weights_a.shape}')
                if isinstance(module, nn.Conv2d):
                    reshape_weight_b = merged_weights_a.permute(1, 0, 2, 3).reshape(b, -1)
                elif isinstance(module, nn.Conv1d):
                    reshape_weight_b = merged_weights_a.permute(1, 0, 2).reshape(b, -1)
                # print(f'reshape_weight_b:{reshape_weight_b.shape}')

                sim_matrix_b = torch.zeros((b, b)) + torch.eye(b)
                for i in range(b):
                    for j in range(b):
                        if i > j:
                            # sim = linear_CKA(reshape_feat[i], reshape_feat[j])
                            # sim = unbias_CKA(reshape_feat[i], reshape_feat[j])
                            sim_b = cosine_similarity(reshape_weight_b[i].unsqueeze(dim=0),
                                                      reshape_weight_b[j].unsqueeze(dim=0))
                            sim_matrix_b[i, j] = sim_matrix_b[j, i] = sim_b

                # print(sim_matrix.shape)
                cluster_labels = hierarchical_clustering(sim_matrix_b, n_clusters=int(b *(1-PR)))
                cluster_idx = [i for i in range(b)]
                # print("Cluster Labels:", cluster_labels, cluster_idx)
                merged_weights, cluster_channel_indices_b = merge_weights_by_cluster(cluster_labels, merged_weights_a,
                                                                                     flag=1)

                # print('2', merged_weights.shape)
                for pruned_name, pruned_module in pruned_model.named_modules():
                    pruned_name = pruned_name.replace('module.', '')

                    if isinstance(pruned_module, (nn.Conv2d, nn.Conv1d)):
                        if pruned_name == name:
                            print(pruned_name, name, merged_weights.shape, pruned_module.weight.data.shape)
                            pruned_module.weight.data = merged_weights
                print('*' * 100)
    print("*" * 100)
    return pruned_model,PR

def initial_model(model,pruned_model,PR,dataset,device):
    #加载model
    if model == 'ResNet56':
        #model_ft = resnet(depth=56, dataset=prog_args.dataset).cuda()
        model_ft = ResNet(depth=56,dataset=dataset).to(device)
    elif model == 'ResNet8':
        model_ft = ResNet(depth=8,dataset=dataset).to(device)
    elif model == 'VTCNN2':
        model_ft = VTCNN2().to(device)
    elif model == 'CNN1D':
        model_ft = ResNet1D(dataset=dataset).to(device)
    elif model == 'SigNet50':
        model_ft = SigNet50(dataset=dataset).to(device)
    # elif model == 'CNN1D_cfg':
    #     #model_ft = ResNet1D_cfg1().to(device)
    else:
        print('Error! There is no model of your choice')

    #加载pruned_model
    if pruned_model == 'ResNet56_pruned':
        #model_ft = resnet(depth=56, dataset=prog_args.dataset).cuda()
        model_p = ResNet_pruned(depth=56,PR=PR,dataset=dataset).to(device)

    elif pruned_model == 'ResNet8_pruned':
        model_p = ResNet_pruned(depth=8,PR=PR,dataset=dataset).to(device)
    elif pruned_model == 'VTCNN2_pruned':
        model_p = VTCNN2_pruned(PR=PR).to(device)
    elif pruned_model == 'CNN1D_pruned':
        model_p = ResNet1D_pruned(PR=PR,dataset=dataset).to(device)
    elif pruned_model == 'SigNet50_pruned':
        model_p = SigNet50_pruned(PR=PR,dataset=dataset).to(device)
    else:
        print('Error! There is no pruned_model of your choice')
    return model_ft, model_p
    # print(model_ft)





def compute_pruning_statistics(model, pruned_model,train_what, device,input_size=(1, 1, 2, 128)):
    """
    计算模型剪枝前后的 FLOPs 和参数量，并输出剪枝率。

    参数:
        model (torch.nn.Module): 原始模型
        pruned_model (torch.nn.Module): 剪枝后的模型
        device (torch.device): 运行设备 (CPU 或 GPU)

    返回:
        dict: 包含 FLOPs 和参数的统计信息
    """
    input_signal = torch.randn(input_size).to(device)
    if train_what == "pruned_model":
        # 计算原始模型和剪枝模型的 FLOPs 和参数量
        original_flops, original_params = profile(model, inputs=(input_signal,))
        pruned_flops, pruned_params = profile(pruned_model, inputs=(input_signal,))

        # 计算剪枝率
        params_pruning_rate = (original_params - pruned_params) / original_params * 100
        flops_pruning_rate = (original_flops - pruned_flops) / original_flops * 100

        # 格式化 FLOPs 和参数
        flops, params = clever_format([original_flops, original_params], "%.2f")
        pruned_flops, pruned_params = clever_format([pruned_flops, pruned_params], "%.2f")
    elif train_what == "model":
        original_flops, original_params = profile(model, inputs=(input_signal,))
        flops, params = clever_format([original_flops, original_params], "%.2f")
        pruned_flops, pruned_params = 0,0
        params_pruning_rate = 0
        flops_pruning_rate = 0


    # 输出结果
    print('Params: {}'.format(params))
    print('Flops: {}'.format(flops))
    print('Params_pruned: {}'.format(pruned_params))
    print('Flops_pruned: {}'.format(pruned_flops))
    print(f"参数剪枝率: {params_pruning_rate:.2f}%")
    print(f"FLOPs 剪枝率: {flops_pruning_rate:.2f}%")

    result_dict = {
        "original_params": params,
        "original_flops": flops,
        "pruned_params": pruned_params,
        "pruned_flops": pruned_flops,
        "params_pruning_rate": f"{params_pruning_rate:.2f}%",
        "flops_pruning_rate": f"{flops_pruning_rate:.2f}%"
    }
    return result_dict


# 示例调用
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# pruning_results = compute_pruning_statistics(model, pruned_model, device)
# write_results_to_csv("pruning_results.csv", pruning_results, args)


def arg_parse():
    parser = argparse.ArgumentParser(description='Signal_diagonal_matrix_CNN arguments.')
    parser.add_argument('--PR', dest='PR', type=float, help='Pruning rate.')
    parser.add_argument('--model', dest='model', type=str, help='Model: CNN1D, ResNet8, ResNet56,VTCNN2')
    parser.add_argument('--pruned_model', dest='pruned_model', type=str, help='pruned_Model: CNN1D_pruned , ResNet8_pruned, ResNet56_pruned,VTCNN2_pruned')
    parser.add_argument('--model_weight', dest='model_weight', type=str,help='load model weight')
    parser.add_argument('--dataset', dest='dataset', type=str,help='Dataset: radio128, radio512, radio1024, all_radio128,all_radio128b, all_radio512')
    parser.set_defaults(PR=0.9, model='SigNet50', pruned_model='SigNet50_pruned',dataset='all_radio128')
    return parser.parse_args()



if __name__ == '__main__':
    args = arg_parse()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.model_weight = f"./pretrained_signal/result/{args.model}_{args.dataset}.pth"

    #加载模型和剪枝模型
    model,pruned_model=initial_model(model=args.model,pruned_model=args.pruned_model,PR=args.PR,dataset=args.dataset,device=device)
    #加载模型参数
    model.load_state_dict(torch.load(args.model_weight,weights_only=True))
    if args.model == "CNN1D" :
        merge_and_update_weights(model, pruned_model, PR=args.PR,first_conv_encountered=True)
    else:
        merge_and_update_weights(model,pruned_model,PR=args.PR)

    torch.save(pruned_model.state_dict(), f"./pruned_model/{args.dataset}/{args.pruned_model}_pr{args.PR}_{args.dataset}_normal.pth")
