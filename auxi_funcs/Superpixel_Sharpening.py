import numpy as np
from sklearn.metrics.pairwise import pairwise_distances




def compute_neighbor_indices(original_matrix):
    """
    输入：某一超像素所有像素的特征矩阵 (N, C)
    输出：top-K、bottom-K、middle-K 的邻接索引
    """
    h, c = original_matrix.shape
    K = int(np.sqrt(h))

    distances = pairwise_distances(original_matrix)   # NxN
    sorted_idx = np.argsort(distances, axis=1)        # 排序索引 NxN

    top_idx = sorted_idx[:, :K]           # 最近 K
    bottom_idx = sorted_idx[:, -K:]       # 最远 K
    middle_idx = sorted_idx[:, K:2*K]     # 中间 K

    return top_idx, bottom_idx, middle_idx, K

def compute_new_feature(original_matrix, neighbor_idx):
    """
    original_matrix: (N,3)
    neighbor_idx: (N,K)
    返回：基于邻域均值的新特征矩阵 (N,3)
    """
    h = original_matrix.shape[0]
    new_matrix = np.zeros((h, 3), dtype=np.float32)

    for i in range(h):
        neighbors = original_matrix[neighbor_idx[i]]
        new_matrix[i] = neighbors.mean(axis=0)

    return new_matrix



def getnew_node_set_sz(node_set_t1,node_set_t2,obj_nums):      #超像素区域，obj_nums超像素的个数
    new_node_set_t1 = []
    new_node_set_t2 = []
    for i in range(obj_nums-1): #遍历每个超像素
        original_matrix_t1=node_set_t1[i]
        original_matrix_t2=node_set_t2[i]
        h,w=original_matrix_t1.shape
        # 计算欧式距离矩阵
        K=int(np.sqrt(h))
        #计算欧式距离矩阵
        #pairwise_distances 函数计算的是 所有像素之间的成对欧式距离。
        # 具体来说，它返回的是一个距离矩阵，其中矩阵中的每个元素表示 original_matrix_t1 中两个像素之间的欧式距离。
        #它用来计算同一个超像素内部，所有像素在 RGB 特征空间中的欧氏距离。计算的是超像素块内部之间像素与像素之间的距离(222,222)
        #distances_t1是一个主对角线为0的对称矩阵，对角线元素相等。因为D = distances_t1，D[i, j] = D[j, i]
        distances_t1 = pairwise_distances(original_matrix_t1)       #original_matrix_t1：222,3表示第一个超像素里面是有222个像素点，每个像素点有3个通道
        distances_t2 = pairwise_distances(original_matrix_t2)       #distances_t2:222,222
        #返回一个距离矩阵，其中矩阵中的每个元素表示 original_matrix_t1 中两个像素之间的欧式距离。
        # 找到每个像素点最相近的点的索引
        #np.argsort返回“排序后的位置索引”，例如[0, 2, 3, 1]
        #: → 所有行（所有像素）
        #0:K → 每行只取前 K 个
        #top_indices_t1:222,14(k)
        top_indices_t1 = np.argsort(distances_t1, axis=1)[:, 0:K]
        top_indices_t2 = np.argsort(distances_t2, axis=1)[:, 0:K]
        #np.argsort(distances_t1, axis=1) 对 distances_t1 矩阵按行进行排序，返回每行元素的 索引，这些索引表示从小到大排序后每个元素的位置。
        #[:, 0:K]这部分代码通过切片 [:, 0:K] 提取排序后的前 K 个元素的索引。


        # 计算邻域节点的均值
        new_matrix_t1=np.zeros([h,3])
        new_matrix_t2 = np.zeros([h, 3])
        for j in range(h):  #循环遍历每个像素（j）,h=222  处理每个超像素的每个像素
            sum_r_t1=0.0
            sum_g_t1=0.0
            sum_b_t1=0.0
            sum_r_t2 = 0.0
            sum_g_t2 = 0.0
            sum_b_t2 = 0.0
            #这里的 sum_r_t1、sum_g_t1、sum_b_t1 分别表示在 t1 时刻的红、绿、蓝通道的总和；sum_r_t2、sum_g_t2、sum_b_t2 是对 t2 时刻的对应操作。
            for k in range(0,K):    #遍历邻域像素（k）表示距离最近的K个
                #累加邻域像素的 RGB 值：
                #使用 top_indices_t1[j, k] 和 top_indices_t2[j, k] 获取第 j 个像素与其最近 K 个邻居的索引，
                # 利用这些索引从 original_matrix_t1 和 original_matrix_t2 中提取对应邻居像素的 RGB 值。
                #对像素 j，把它最像的 K 个像素的 R/G/B 取出来累加。
                sum_r_t1+=original_matrix_t1[top_indices_t1[j,k],0]
                sum_g_t1 += original_matrix_t1[top_indices_t1[j, k], 1]
                sum_b_t1 += original_matrix_t1[top_indices_t1[j, k], 2]

                sum_r_t2 += original_matrix_t2[top_indices_t2[j, k], 0]
                sum_g_t2 += original_matrix_t2[top_indices_t2[j, k], 1]
                sum_b_t2 += original_matrix_t2[top_indices_t2[j, k], 2]

            # 计算邻域平均值并更新新矩阵
            new_matrix_t1[j,0]=sum_r_t1/(K)#+original_matrix_t1[j,0]*0.9
            new_matrix_t1[j, 1] = sum_g_t1 / (K)#+original_matrix_t1[j,1]*0.9
            new_matrix_t1[j, 2] = sum_b_t1 / (K)#+original_matrix_t1[j,2]*0.9
            #对每个像素 j，通过计算其最近 K 个邻居的 RGB 通道的均值来更新 new_matrix_t1 和 new_matrix_t2 中的值。

            new_matrix_t2[j, 0] = sum_r_t2 /(K)#+original_matrix_t2[j,0]*0.9
            new_matrix_t2[j, 1] = sum_g_t2 / (K)#+original_matrix_t2[j,1]*0.9
            new_matrix_t2[j, 2] = sum_b_t2 / (K)#+original_matrix_t2[j,2]*0.9

        #转换数据类型并存储
        new_matrix_t1=new_matrix_t1.astype('float32')
        new_matrix_t2 = new_matrix_t2.astype('float32')
        new_node_set_t1.append(new_matrix_t1)
        new_node_set_t2.append(new_matrix_t2)
    return new_node_set_t1,new_node_set_t2
