import os
import shutil
import pandas as pd

# 加载CSV文件
csv_file_path = 'train.csv'  # 替换为你的CSV文件路径
df = pd.read_csv(csv_file_path)

# 创建目标数据集文件夹
dataset_dir = 'bisai/dataset'
os.makedirs(dataset_dir, exist_ok=True)

# 根据ClassId创建子文件夹并移动图像
for class_id in df['ClassId'].unique():
    class_folder = os.path.join(dataset_dir, f'class_{class_id}')
    os.makedirs(class_folder, exist_ok=True)

    # 获取该类别对应的所有图像
    images_to_move = df[df['ClassId'] == class_id]['ImageId']

    for image_id in images_to_move:
        source_path = os.path.join('bisai/images', image_id)
        destination_path = os.path.join(class_folder, image_id)

        if os.path.exists(source_path):
            shutil.move(source_path, destination_path)
        else:
            print(f"Image {source_path} does not exist.")

print("数据集已成功创建！")
