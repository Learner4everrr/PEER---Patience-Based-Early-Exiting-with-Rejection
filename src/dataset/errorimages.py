import medmnist
from medmnist import INFO
from torchvision import transforms
from PIL import Image
import numpy as np

def save_medmnist_test_image(dataset_name, image_index, save_path):
    # 获取数据集信息
    info = INFO[dataset_name]
    DataClass = getattr(medmnist, info['python_class'])

    # 定义转换
    data_transform = transforms.Compose([
        transforms.ToPILImage()
    ])

    # 加载测试集
    test_dataset = DataClass(split='test', size=224, download=True, transform=None, root="/panfs/jay/groups/4/zhan1386/zhan8023/patience_based_earlyexiting_reject/src/data/medmnist")

    # 获取指定图片
    img, label = test_dataset[image_index]
    # Convert PIL Image to numpy array if needed
    if isinstance(img, Image.Image):
        img = np.array(img)
    elif hasattr(img, 'numpy'):
        img = img.numpy()
    if len(img.shape) == 3 and img.shape[0] == 1:  # 单通道
        img = img.squeeze(0)
    pil_img = Image.fromarray((img * 255).astype('uint8')) if img.max() <= 1 else Image.fromarray(img.astype('uint8'))

    # 保存图片
    pil_img.save(save_path)
    print(f"Saved image {image_index} from {dataset_name} testset to {save_path}")

# 示例用法
save_medmnist_test_image('dermamnist', 18, 'test_image.png')