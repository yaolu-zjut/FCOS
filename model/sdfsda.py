from signet import *
import torch
import torch.nn as nn



def print_model_layers_output_shapes(model, input_tensor):
    """
    遍历模型的每一层并打印其输出 shape。
    使用 forward hook 实现。

    参数：
        model: PyTorch 模型
        input_tensor: 输入张量（如 torch.randn(B, C, L)）
    """
    print("模型结构信息（包括每层输出 shape）:")
    print("=" * 60)

    hooks = []
    layer_names = {}

    def register_hook(module):
        def hook(module, input, output):
            class_name = module.__class__.__name__
            layer_id = id(module)
            name = layer_names.get(layer_id, class_name)
            print(f"{name:<30s} | Output shape: {tuple(output.shape)}")

        if not isinstance(module, nn.Sequential) and not isinstance(module, nn.ModuleList) and not (module == model):
            hooks.append(module.register_forward_hook(hook))

    # 为每一层注册 hook
    for name, module in model.named_modules():
        if name != "":
            layer_names[id(module)] = name
        register_hook(module)

    # forward 一次数据以触发 hook
    model.eval()
    with torch.no_grad():
        _ = model(input_tensor)

    # 清理 hook
    for h in hooks:
        h.remove()

    print("=" * 60)


# 示例用法：
model = SigNet50()
model_pruned = SigNet50_pruned()
dummy_input = torch.randn(1, 1,2, 128)  # (batch_size, channels, length)
print_model_layers_output_shapes(model, dummy_input)
print("*"*100)
print_model_layers_output_shapes(model_pruned, dummy_input)