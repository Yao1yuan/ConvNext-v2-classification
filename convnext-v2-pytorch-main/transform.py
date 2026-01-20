import torch
from model import convnextv2_base as create_model

import onnx
import onnxruntime as ort

def convert_pth_to_onnx(pth_path, onnx_path, num_classes=2, img_size=224):
    # 创建模型实例
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=num_classes).to(device)

    # 加载训练好的权重
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.eval()  # 设置为评估模式[1,4](@ref)

    # 创建虚拟输入（需与训练时输入尺寸一致）
    dummy_input = torch.randn(1, 3, img_size, img_size).to(device)

    # 导出ONNX模型
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,  # 包含模型权重
        opset_version=11,  # 推荐使用较新版本[8](@ref)
        do_constant_folding=True,  # 常量折叠优化
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},  # 支持动态batch[1](@ref)
            'output': {0: 'batch_size'}
        }
    )
    print(f"Successfully exported ONNX model to {onnx_path}")


if __name__ == "__main__":
    convert_pth_to_onnx(
        pth_path="./weights/best_model.pth",
        onnx_path="./weights/model.onnx",
        num_classes=2,
        img_size=224
    )
    # 验证模型格式正确性
    onnx_model = onnx.load("./weights/model.onnx")
    onnx.checker.check_model(onnx_model)  # [5](@ref)

    # 验证推理一致性
    ort_session = ort.InferenceSession("./weights/model.onnx")
    dummy_input = torch.randn(1, 3, 224, 224).numpy()
    outputs = ort_session.run(None, {'input': dummy_input})
    print("ONNX输出形状:", outputs[0].shape)  # 应为(1,2)