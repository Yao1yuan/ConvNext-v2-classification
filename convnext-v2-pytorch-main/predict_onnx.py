import os
import json
import numpy as np
from PIL import Image
import onnxruntime as ort
from torchvision import transforms
from tqdm import tqdm
from pandas.core.frame import DataFrame


def main():
    # 配置ONNX Runtime参数
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']  # GPU优先[8](@ref)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4  # 设置并行线程数[8](@ref)

    # 初始化ONNX推理会话
    model_onnx_path = "./weights/model.onnx"  # 替换为转换好的ONNX模型路径
    session = ort.InferenceSession(model_onnx_path,
                                   providers=providers,
                                   sess_options=options)

    # 预处理配置（保持与训练时一致）
    img_size = 224
    data_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载类别标签
    with open('./class_indices.json', "r") as f:
        class_indict = json.load(f)

    # 处理测试集
    test_dir = "./tests"
    paths = os.listdir(test_dir)
    path_list, class_list = [], []

    for filename in tqdm(paths):
        img_path = os.path.join(test_dir, filename)
        img = Image.open(img_path).convert('RGB')

        # 预处理并转换为numpy数组
        input_tensor = data_transform(img).unsqueeze(0)
        input_array = input_tensor.numpy().astype(np.float32)  # 转换为float32类型[7](@ref)

        # ONNX推理
        input_name = session.get_inputs()[0].name  # 获取输入节点名称[2](@ref)
        output_name = session.get_outputs()[0].name  # 获取输出节点名称[2](@ref)
        outputs = session.run([output_name], {input_name: input_array})[0]

        # 后处理
        probabilities = np.exp(outputs) / np.sum(np.exp(outputs))  # softmax
        pred_class = np.argmax(probabilities)

        path_list.append(filename)
        class_list.append(class_indict[str(pred_class)][:-1])

    # 保存结果
    result_df = DataFrame({"filename": path_list, "class": class_list})
    result_df.to_csv('results.csv', index=False, header=False)


if __name__ == '__main__':
    main()