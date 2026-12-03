import numpy as np
import matplotlib.pyplot as plt
from skimage.segmentation import slic
from skimage.util import img_as_float
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage.segmentation import slic, mark_boundaries


#-------------两个版本------------#
def joint_superpixel_segmentation(image_t1, image_t2, seg_scal=2500):
    """
    Map RGB and SAR images to a shared feature space for joint superpixel segmentation。

    Args:
        Image_t1: First time image (H, W, C) - e.g. RGB image
        Image_t2: Second time image (H, W, C) - such as SAR image
        Seg.scale: Approximate number of superpixels

    Returns:
        segments: Hyperpixel label matrix (H, W)
    """
    # 1. Extract features from two images (assuming direct use of RGB or reflection intensity features of the images)

    # Flatten the pixels of two images into one-dimensional features
    h, w, c1 = image_t1.shape
    _, _, c2 = image_t2.shape

    # Unfold the pixel values of two images into a two-dimensional matrix (with each row representing a pixel's feature)
    features_t1 = image_t1.reshape(-1, c1)  # shape: (h * w, c1)
    features_t2 = image_t2.reshape(-1, c2)  # shape: (h * w, c2)

    # 2. Standardize the features of two images
    scaler = StandardScaler()
    features_t1_scaled = scaler.fit_transform(features_t1)
    features_t2_scaled = scaler.fit_transform(features_t2)

    # 3. Merge the features of two modalities
    combined_features = np.concatenate((features_t1_scaled, features_t2_scaled), axis=1)

    # 4. Using PCA to map the features of two modalities to a shared feature space
    #apply PCA (Principal Components Analysis) to map 𝑍𝑖 to a lower-dimensional space,
    # compressing noise and capturing temporal differences, thus constructing the shared feature space:
    pca = PCA(n_components=3)
    shared_feature_space = pca.fit_transform(combined_features)

    # 5. Using SLIC for superpixel segmentation
    sup_pixel = slic(shared_feature_space.reshape(h, w, -1), n_segments=seg_scal, compactness=10.0, sigma=1)
    # This is the number of superpixels：
    N = sup_pixel.max()

    # ---------------------------------visualized code--------------------------------------#
    # img_t2_with_boundaries_yellow = mark_boundaries(image_t2, sup_pixel, color=(1, 1, 0), outline_color=(1, 1, 0))
    # img_t1_with_boundaries_yellow = mark_boundaries(image_t1, sup_pixel, color=(1, 1, 0), outline_color=(1, 1, 0))

    #Display the original image and the image marked with yellow borders“
    # plt.figure(figsize=(10, 5))

    # show:
    # plt.subplot(2, 2, 1)
    # plt.imshow(image_t2)
    # plt.title("Original Image")
    # plt.axis('off')

    #
    # plt.subplot(2, 2, 2)
    # plt.imshow(img_t2_with_boundaries_yellow)
    # plt.title("Superpixel Boundaries (Yellow)")
    # plt.axis('off')

    # plt.subplot(2, 2, 3)
    # plt.imshow(image_t1)
    # plt.title("Original Image1")
    # plt.axis('off')

    # plt.subplot(2, 2, 4)
    # plt.imshow(img_t1_with_boundaries_yellow)
    # plt.title("Superpixel Boundaries (Yellow)")
    # plt.axis('off')
    #
    # plt.show()
    # ---------------------------------visualized code--------------------------------------#
    return sup_pixel  # Return superpixel label




def relabel_segmentation(seg):
    """
    Organize any scattered labels into continuous labels: 1, 2, 3, N
    """
    old_labels = np.unique(seg)
    mapping = {old: new for new, old in enumerate(old_labels, start=1)}

    seg_new = np.zeros_like(seg)
    for old, new in mapping.items():
        seg_new[seg == old] = new
    return seg_new

def joint_superpixel_segmentation_adaptive(
        image_t1, image_t2,
        seg_scal=2500,
        tau=0.25,            #
        fine_scale_ratio=0.3 # Scale proportion of second level SLIC：
    ):
    """
    1) Firstly, join SLIC to obtain coarse superpixels
    2) Using double time difference values as a prior graph of changes
    3) Perform a second local subdivision on superpixels in high variation areas
    """

    h, w, c1 = image_t1.shape
    _, _, c2 = image_t2.shape

    # ========== 1. Building a joint feature space ==========
    features_t1 = image_t1.reshape(-1, c1)
    features_t2 = image_t2.reshape(-1, c2)

    scaler = StandardScaler()
    f1 = scaler.fit_transform(features_t1)
    f2 = scaler.fit_transform(features_t2)

    combined_features = np.concatenate((f1, f2), axis=1)

    pca = PCA(n_components=3)
    shared_feature_space = pca.fit_transform(combined_features)
    shared = shared_feature_space.reshape(h, w, 3)

    # ========== 2. Coarse SLIC ==========
    Cosup = slic(shared, n_segments=seg_scal, compactness=10, sigma=1, start_label=1)
    obj_nums = Cosup.max() + 1

    # ========== 3. Construct a prior graph M (x, y) for changes ==========
    M = np.linalg.norm(f1 - f2, axis=1).reshape(h, w)
    M = (M - M.min()) / (M.max() - M.min() + 1e-8)

    # ========== 4. Calculate the average change intensity of each superpixel ==========
    mean_change = []
    for idx in range(1, obj_nums):
        mask = (Cosup == idx)
        mean_change.append(M[mask].mean())

    mean_change = np.array(mean_change)

    # ========== 5.Adaptive Local SLIC: Subdivision of High Variation Regions==========
    Cosup_adaptive = Cosup.copy()
    next_label = obj_nums

    fine_seg_count = int(seg_scal * fine_scale_ratio)  # 第二级 SLIC 的规模

    for idx in range(1, obj_nums):
        if mean_change[idx - 1] < tau:
            continue  #

        mask = (Cosup == idx)
        coords = np.where(mask)

        # local patch：
        patch_t1 = image_t1[coords]
        patch_t2 = image_t2[coords]

        # Local feature construction：
        f1_patch = scaler.fit_transform(patch_t1)
        f2_patch = scaler.fit_transform(patch_t2)
        combined_patch = np.concatenate((f1_patch, f2_patch), axis=1)

        shared_patch = PCA(n_components=3).fit_transform(combined_patch)


        L = len(shared_patch)
        side = int(np.sqrt(L))
        if side * side != L:
            continue

        patch_img = shared_patch.reshape(side, side, 3)

        # Local SLIC：
        local_sup = slic(
            patch_img,
            n_segments=max(5, int(fine_seg_count * (side*side)/(h*w))),
            compactness=10, sigma=1, start_label=0
        )

        # Mapping back to the entire image: assigning a new global label to each local SLIC label
        local_map = {}
        for lid in np.unique(local_sup):
            local_map[lid] = next_label
            next_label += 1

        # rturn Cosup_adaptive
        ptr = 0
        for i, j in zip(coords[0], coords[1]):
            lid = local_sup.flat[ptr]
            Cosup_adaptive[i, j] = local_map[lid]
            ptr += 1

    Cosup_adaptive = relabel_segmentation(Cosup_adaptive)
    return Cosup_adaptive


