import os
import numpy as np
from skimage import io
import cv2

def load_dataset(dataset):
    """
    Load images and ground truth for different datasets.
    Applies normalization and 5x5 mean filtering (multi-channel compatible).

    Returns:
        image_t1: first time image (H,W,C)
        image_t2: second time image (H,W,C)
        Ref_gt: ground truth, first channel
        opt: dict with type_t1 and type_t2 ('optical' or 'sar')
    """
    # 根目录：RIEM_python/
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_dir = os.path.join(root_dir, 'datasets')

    # --- Load dataset ---
    if dataset == '1_Italy':
        image_t1 = io.imread(os.path.join(data_dir, 'Italy_1.bmp'))
        image_t2 = io.imread(os.path.join(data_dir, 'Italy_2.bmp'))
        gt = io.imread(os.path.join(data_dir, 'Italy_gt.bmp'))
        opt = {'type_t1':'optical', 'type_t2':'optical'}
        Ref_gt = gt[:, :, 0].astype(float)  #这里是因为1-Italy的label是3通道的，所以要删除一个通道
        print(np.unique(Ref_gt), '#1-Italy的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_shuguang':
        image_t1 = io.imread(os.path.join(data_dir, 'shuguang_1.bmp'))
        image_t2 = io.imread(os.path.join(data_dir, 'shuguang_2.bmp'))
        gt = io.imread(os.path.join(data_dir, 'shuguang_gt.bmp'))
        opt = {'type_t1': 'sar', 'type_t2': 'optical'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '#2-shuguang的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_YellowRiver':
        image_t1 = io.imread(os.path.join(data_dir, 'YellowRiver_1.jpg'))
        image_t2 = io.imread(os.path.join(data_dir, 'YellowRiver_2.jpg'))
        gt = io.imread(os.path.join(data_dir, 'YellowRiver_gt.bmp'))
        opt = {'type_t1': 'sar', 'type_t2': 'sar'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '#1-YellowRiver的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_Gloucester':
        image_t1 = io.imread(os.path.join(data_dir, 'Gloucester1_1.png'))
        image_t2 = io.imread(os.path.join(data_dir, 'Gloucester1_2.png'))
        gt = io.imread(os.path.join(data_dir, 'Gloucester1_gt.png'))
        opt = {'type_t1': 'optical', 'type_t2': 'optical'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '1-Gloucester的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '2_Gloucester':
        image_t1 = io.imread(os.path.join(data_dir, 'Gloucester2_1.png'))
        image_t2 = io.imread(os.path.join(data_dir, 'Gloucester2_2.png'))
        gt = io.imread(os.path.join(data_dir, 'Gloucester2_gt.png'))
        opt = {'type_t1': 'optical', 'type_t2': 'sar'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '2-Gloucester的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_SutterCounty':
        image_t1 = io.imread(os.path.join(data_dir, 'SutterCounty_1.png'))
        image_t2 = io.imread(os.path.join(data_dir, 'SutterCounty_2.png'))
        gt = io.imread(os.path.join(data_dir, 'SutterCounty_gt.png'))
        opt = {'type_t1': 'optical', 'type_t2': 'optical'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '1-SutterCounty,的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_Texas':
        image_t1 = io.imread(os.path.join(data_dir, 'Texas_1.png'))
        image_t2 = io.imread(os.path.join(data_dir, 'Texas_2.png'))
        gt = io.imread(os.path.join(data_dir, 'Texas_gt.png'))
        opt = {'type_t1': 'optical', 'type_t2': 'optical'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '1-Texas,的标签检查一下是不是0和255，必须是黑白值')
    elif dataset == '1_Toulouse':
        image_t1 = io.imread(os.path.join(data_dir, 'Toulouse_1.png'))
        image_t2 = io.imread(os.path.join(data_dir, 'Toulouse_2.png'))
        gt = io.imread(os.path.join(data_dir, 'Toulouse_gt.png'))
        opt = {'type_t1': 'optical', 'type_t2': 'optical'}
        Ref_gt = gt     #这里不用删除通道,
        print(np.unique(Ref_gt), '1-Toulouse,的标签检查一下是不是0和255，必须是黑白值')

    # 这里可以按照你的需要继续添加 #2~#9
    else:
        raise ValueError(f"Dataset not recognized: {dataset}")

    # --- Extract Ref_gt (first channel) ---
    # Ref_gt = gt[:,:,0].astype(float)

    # --- Convert images to float ---
    image_t1 = image_t1.astype(float)
    image_t2 = image_t2.astype(float)

    # --- Normalize images ---
    def normalize_image(image, img_type):
        """Normalize optical or SAR images"""
        if img_type == 'optical':
            imnor = (image - image.min()) / (image.max() - image.min())
        elif img_type == 'sar':
            pos_mask = image > 0
            min_pos = image[pos_mask].min() if np.any(pos_mask) else 1.0
            image[~pos_mask] = min_pos
            image = np.log(image + 1)
            imnor = (image - image.min()) / (image.max() - image.min())
        else:
            raise ValueError("img_type must be 'optical' or 'sar'")
        return imnor

    image_t1 = normalize_image(image_t1, opt['type_t1'])
    image_t2 = normalize_image(image_t2, opt['type_t2'])

    # --- 5x5 Mean Filter (multi-channel compatible) ---
    kernel = np.ones((5,5), np.float32) / 25

    def mean_filter_multichannel(image, kernel):
        """Apply 2D mean filter on each channel"""
        filtered = np.zeros_like(image)
        for c in range(image.shape[2]):
            filtered[:,:,c] = cv2.filter2D(image[:,:,c], -1, kernel)
        return filtered

    image_t1 = mean_filter_multichannel(image_t1, kernel)
    image_t2 = mean_filter_multichannel(image_t2, kernel)

    return image_t1, image_t2, Ref_gt, opt
#----------------将SAR图像转为optical图像-------------------------#
def gray_to_multiscale3(img2d, sigmas=(1.0, 2.0), ksize=0):
    """
    img2d: (H,W) 单通道，建议已归一化到 [0,1] 或 [0,255]
    sigmas: 两个尺度
    return: (H,W,3)
    """
    img = img2d.astype(np.float32)

    # 两个不同尺度的高斯平滑
    blur1 = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigmas[0])
    blur2 = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigmas[1])

    # 堆叠成 3 通道
    out = np.stack([img, blur1, blur2], axis=-1)
    return out

