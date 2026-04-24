import os
import pandas as pd

# 设置路径
results_path = 'runs/predict-cls-test/exp7/labels'  # 预测结果文本文件的路径
csv_file = 'test-adam-300.csv'  # 输出的CSV文件名

# 初始化存储结果的列表
results = []

# 遍历结果目录中的每个文件
for filename in os.listdir(results_path):
    if filename.endswith('.txt'):
        # 获取图像的基础名称
        image_name = filename.replace('.txt', '.jpg')  # 假设图像是.jpg格式
        with open(os.path.join(results_path, filename), 'r') as file:
            # 读取第一行
            first_line = file.readline().strip()
            if first_line:  # 确保第一行不为空
                parts = first_line.split()
                class_id = int(parts[1])  # 提取类别ID（第二个元素）
                results.append({
                    'ImageId': image_name,
                    'ClassId': class_id
                })


# 将结果转换为DataFrame
df = pd.DataFrame(results)

# 保存为CSV文件
df.to_csv(csv_file, index=False)

print(f"Predictions saved to {csv_file}")
