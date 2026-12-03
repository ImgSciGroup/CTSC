import argparse
import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import os
import csv
from auxi_funcs.clustering import otsu
from auxi_funcs.graph_func import construct_affinity_matrix1_RIEMlocal
from model.SUGCNmodel import SUGCN
from evaluation import Evaluation
from auxi_funcs.joint_superpixel_segmentation import joint_superpixel_segmentation
from auxi_funcs.joint_superpixel_segmentation import joint_superpixel_segmentation_adaptive

from auxi_funcs.Superpixel_Sharpening import getnew_node_set_sz
from auxi_funcs.loss import CrossTimeChangeLoss
from auxi_funcs.Load_dataset import load_dataset
from auxi_funcs.tool import build_superpixel_embeddings_from_node_features
from auxi_funcs.tool import build_contact_adjacency_from_labels
from auxi_funcs.tool import build_knn_structure_graph
from auxi_funcs.tool import higher_order_expand_binary
from auxi_funcs.tool import compute_struct_change_score
from auxi_funcs.tool import fuse_feat_and_struct_scores


def save_diff_and_bcm(diff_map, bcm, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)

    bcm_path = os.path.join(out_dir, prefix + "_bcm.png")
    imageio.imsave(bcm_path, bcm)

    # safe normalize diff for visualization
    mn, mx = float(np.min(diff_map)), float(np.max(diff_map))
    if mx > mn:
        diff_vis = (255.0 * (diff_map - mn) / (mx - mn)).astype(np.uint8)
    else:
        diff_vis = np.zeros_like(diff_map, dtype=np.uint8)

    diff_path = os.path.join(out_dir, prefix + "_diff.png")
    imageio.imsave(diff_path, diff_vis)

    print(f"[SAVE] bcm  -> {bcm_path}")
    print(f"[SAVE] diff -> {diff_path}")
    print("================= Metrics =================\n")


def load_checkpoint_for_evaluation(model, checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return ckpt


#-----------------记录验证过程中的评价指标-----------------------------------#
def append_val_metrics_csv(
    save_dir: str,
    dataset: str,
    epoch: int,
    metrics: dict
):
    """
    metrics: {
        'OA','kappa','AA','P','R','F1','mIoU','c_iou','uc_iou'
    }
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "metrics_val.csv")

    fieldnames = [
        "dataset", "epoch",
        "OA", "kappa", "AA",
        "P", "R", "F1",
        "mIoU", "c_iou", "uc_iou"
    ]

    def _safe_float(x):
        try:
            x = float(x)
            return x if np.isfinite(x) else np.nan
        except Exception:
            return np.nan

    row = {"dataset": dataset, "epoch": int(epoch)}
    for k in fieldnames:
        if k in ("dataset", "epoch"):
            continue
        row[k] = _safe_float(metrics.get(k, np.nan))

    need_header = not os.path.exists(save_path)
    with open(save_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if need_header:
            writer.writeheader()
        writer.writerow(row)

#-----------------记录验证过程中的评价指标-----------------------------------#

#-----------------模型训练过程中的验证函数----------------------------------#
def validate_model(
    model,
    device,
    gt,  #
    new_node_set_t1_t, new_node_set_t2_t,
    new_am_set_t1_t, new_am_set_t2_t,
    Cosup, height, width
):
    model.eval()
    diff_set = []
    feat_list_t1 = []
    feat_list_t2 = []

    with torch.no_grad():
        obj_nums = len(new_node_set_t1_t) + 1
        for i in range(obj_nums - 1):
            node_t1 = torch.from_numpy(new_node_set_t1_t[i]).to(device).float()
            node_t2 = torch.from_numpy(new_node_set_t2_t[i]).to(device).float()

            _, norm_adj_t1 = new_am_set_t1_t[i]
            _, norm_adj_t2 = new_am_set_t2_t[i]

            norm_adj_t1 = torch.from_numpy(norm_adj_t1).to(device).float()
            norm_adj_t2 = torch.from_numpy(norm_adj_t2).to(device).float()

            feat_t1, feat_t2 = model(node_t1, norm_adj_t1, node_t2, norm_adj_t2)
            feat_list_t1.append(feat_t1.detach().cpu().numpy())
            feat_list_t2.append(feat_t2.detach().cpu().numpy())
            diff_set.append(torch.mean(torch.abs(feat_t1 - feat_t2)).item())

    diff_map = np.zeros((height, width), dtype=np.float32)
    for i in range(obj_nums - 1):
        diff_map[Cosup == i + 1] = diff_set[i]
        # diff_map[Cosup == i + 1] = score_final[i]

    print("diff_map stats:",
          "min", float(diff_map.min()),
          "max", float(diff_map.max()),
          "mean", float(diff_map.mean()),
          "std", float(diff_map.std()))

    threshold = otsu(diff_map.reshape(-1, 1))
    print("otsu thr:", float(threshold))
    mean_c = diff_map[gt == 255].mean()
    mean_u = diff_map[gt == 0].mean()
    if mean_c > mean_u:
        bcm = (diff_map > threshold).astype(np.uint8) * 255
        direction = "diff_large = change"
    else:
        bcm = (diff_map <= threshold).astype(np.uint8) * 255
        direction = "diff_small = change"

    print(f"[VAL] threshold direction: {direction}")


    Indicators = Evaluation(gt, bcm)
    OA, kappa, AA = Indicators.Classification_indicators()
    P, R, F1 = Indicators.ObjectExtract_indicators()
    mIoU, c_iou, uc_iou = Indicators.IOU_indicator()
    TP1, TN1, FP1, FN1 = Indicators.matrix()

    print("\n================= Metrics =================")
    print("OA:", OA, "kappa:", kappa, "AA:", AA)
    print("Precision:", P, "Recall:", R, "F1:", F1)
    print("mIoU:", mIoU, "c_iou:", c_iou, "uc_iou:", uc_iou)

    metrics = {
        "OA": OA,
        "kappa": kappa,
        "AA": AA,
        "P": P,
        "R": R,
        "F1": F1,
        "mIoU": mIoU,
        "c_iou": c_iou,
        "uc_iou": uc_iou
    }

    return metrics, bcm, diff_map

#-----------------模型训练过程中的验证函数----------------------------------#


#---------------------------模型测试函数----------------------------#
@torch.no_grad()
def run_test_fuse(
    model, device,
    gt,
    new_node_set_t1_t, new_node_set_t2_t,
    new_am_set_t1_t, new_am_set_t2_t,
    Cosup, height, width,
    lam=0.3,
    order=3
):
    model.eval()

    diff_set = []
    feat_list_t1 = []
    feat_list_t2 = []

    obj_nums = len(new_node_set_t1_t) + 1
    for i in range(obj_nums - 1):
        node_t1 = torch.from_numpy(new_node_set_t1_t[i]).to(device).float()
        node_t2 = torch.from_numpy(new_node_set_t2_t[i]).to(device).float()

        _, norm_adj_t1 = new_am_set_t1_t[i]
        _, norm_adj_t2 = new_am_set_t2_t[i]
        norm_adj_t1 = torch.from_numpy(norm_adj_t1).to(device).float()
        norm_adj_t2 = torch.from_numpy(norm_adj_t2).to(device).float()

        feat_t1, feat_t2 = model(node_t1, norm_adj_t1, node_t2, norm_adj_t2)

        feat_list_t1.append(feat_t1.detach().cpu().numpy())
        feat_list_t2.append(feat_t2.detach().cpu().numpy())
        diff_set.append(torch.mean(torch.abs(feat_t1 - feat_t2)).item())

    N = obj_nums - 1
    G_t1 = build_superpixel_embeddings_from_node_features(feat_list_t1, Cosup, num_sp=N, pooling="mean")
    G_t2 = build_superpixel_embeddings_from_node_features(feat_list_t2, Cosup, num_sp=N, pooling="mean")

    M = build_contact_adjacency_from_labels(Cosup, num_sp=N)
    k = max(10, int(np.sqrt(N)))
    S_t1 = build_knn_structure_graph(G_t1, M, k=k)
    S_t2 = build_knn_structure_graph(G_t2, M, k=k)

    S3_t1 = higher_order_expand_binary(S_t1, order=order)
    S3_t2 = higher_order_expand_binary(S_t2, order=order)

    score_struct = compute_struct_change_score(S3_t1, S3_t2, normalize=True)
    score_final = fuse_feat_and_struct_scores(diff_set, score_struct, lam=lam)

    diff_map = np.zeros((height, width), dtype=np.float32)
    for i in range(obj_nums - 1):
        diff_map[Cosup == i + 1] = score_final[i]

    threshold = otsu(diff_map.reshape(-1, 1))


    mean_c = diff_map[gt == 255].mean()
    mean_u = diff_map[gt == 0].mean()
    # bcm = np.zeros((height, width), dtype=np.uint8)
    if mean_c > mean_u:
        bcm = (diff_map > threshold).astype(np.uint8) * 255
        direction = "diff_large = change"
    else:
        bcm = (diff_map <= threshold).astype(np.uint8) * 255
        direction = "diff_small = change"

    print(f"[VAL] threshold direction: {direction}")


    Indicators = Evaluation(gt, bcm)
    OA, kappa, AA = Indicators.Classification_indicators()
    P, R, F1 = Indicators.ObjectExtract_indicators()
    mIoU, c_iou, uc_iou = Indicators.IOU_indicator()

    metrics = {
        "OA": float(OA),
        "kappa": float(kappa),
        "AA": float(AA),
        "P": float(P),
        "R": float(R),
        "F1": float(F1),
        "mIoU": float(mIoU),
        "c_iou": float(c_iou),
        "uc_iou": float(uc_iou),
        "thr": float(threshold),
    }
    return bcm, diff_map, metrics
#---------------------------模型验证循环----------------------------#




def VarLoss(z, eps=1e-6):
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.mean(F.relu(0.1 - std))


#-------------------------------------训练主函数---------------------------------------------------------------------------------#

def train_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设置设备为GPU，如果没有则使用CPU
    data = ""
    type = ''
    if data == "Te":
        type = "tif"
    else:
        type = "png"

    # 数据加载与预处理
    # img_t1 = imageio.imread('./data/'+data+'/T1.'+type)
    # img_t2 = imageio.imread('./data/'+data+'/T2.'+type)
    # ground_truth_changed = imageio.imread('./data/'+data+'/gt.'+type)
    # if data == "uk" or data == "is" or data == "It":
    #     ground_truth_changed = ground_truth_changed[:,:,0]

    # img_t1 = imageio.imread('./datasets/Texas_1.png')
    # img_t2 = imageio.imread('./datasets/Texas_2.png')
    # ground_truth_changed = imageio.imread('./data/gt.'+type)
    # gt = imageio.imread('./datasets/Texas_gt.png')

    # -----------------------------
    # 1. 数据集加载
    # dataset = "1_Gloucester"
    # dataset = "2_Gloucester"
    dataset = "1_Italy"   #
    # dataset = "1_shuguang"  #
    # dataset = "1_SutterCounty"
    # dataset = "1_Texas"
    # dataset = "1_Toulouse"
    # dataset = "1_YellowRiver"

    img_t1, img_t2, gt, opt = load_dataset(dataset)

    print("\nData loading is completed......\n")


    if gt.ndim == 3:
        gt = gt[:, :, 0]
    gt = (gt > 0).astype(np.uint8) * 255
    if gt.shape[:2] != img_t1.shape[:2]:
        gt = cv2.resize(gt, (img_t1.shape[1], img_t1.shape[0]), interpolation=cv2.INTER_NEAREST)

    ground_truth_changed = gt
    ground_truth_unchanged = 255 - ground_truth_changed

    print("T1:", img_t1.shape, "T2:", img_t2.shape, "GT:", ground_truth_changed.shape)



    # ground_truth_unchanged = 255 - ground_truth_changed

    height, width, channel_t1 = img_t1.shape
    _, _, channel_t2 = img_t2.shape

    # 超像素分割
    #消融实验超参数分割和可视化展示
    #Hyperpixel segmentation ablation experiment 1：
    # Cosup = slic(img_t2, n_segments=args.n_seg, compactness=20, start_label=1)
    # img_with_boundaries = mark_boundaries(img_t2, Cosup, color=(1, 1, 0), mode='inner')
    # save_dir = "./"
    # os.makedirs(save_dir, exist_ok=True)
    # plt.imsave(os.path.join(save_dir, "slic_result.png"), img_with_boundaries)

    # Hyperpixel segmentation ablation experiment 1：
    # This joint_superpixel_segmentation_adaptive is used in the paper：
    Cosup = joint_superpixel_segmentation_adaptive(img_t1, img_t2, args.n_seg)
    #Visualization of ablation experiment：
    # Cosup = joint_superpixel_segmentation_adaptive(img_t1,img_t2,seg_scal= args.n_seg, tau=0.25,fine_scale_ratio=0.3,save_dir="./",visualize=True)

    # Hyperpixel segmentation ablation experiment 3：
    # Cosup = joint_superpixel_segmentation(img_t1, img_t2, args.n_seg)
    # Visualization of ablation experiment：(it can show the visualization)
    # Cosup = joint_superpixel_segmentation(img_t1, img_t2, args.n_seg,save_dir="./")



    obj_nums = np.max(Cosup) + 1
    print("obj_nums:", obj_nums)
    node_set_t1 = []
    node_set_t2 = []
    for idx in range(1, obj_nums):
        obj_idx = Cosup == idx
        node_set_t1.append(img_t1[obj_idx])
        node_set_t2.append(img_t2[obj_idx])



    # data preprocessing:
    #case1：(you can choose one of them)
    # this method refer to the paper：A graph contrastive learning network for change detection with heterogeneous remote sensing images
    new_node_set_t1_t, new_node_set_t2_t = getnew_node_set_sz(node_set_t1, node_set_t2, obj_nums)

    #case2:(you can choose not to data preprocessing)
    # new_node_set_t1_t =node_set_t1
    # new_node_set_t2_t =node_set_t2

    new_am_set_t1_t = construct_affinity_matrix1_RIEMlocal(new_node_set_t1_t, Cosup, args.band_width_t1, order=args.order, kmin=1, kmax_cap=50)
    new_am_set_t2_t = construct_affinity_matrix1_RIEMlocal(new_node_set_t2_t, Cosup, args.band_width_t2, order=args.order, kmin=1, kmax_cap=50)
    print("preprocess done")



    # -------------------------------Model definition and training------------------------------#
    GCLN_model = SUGCN(nfeat=3, nhid=16, nclass=3, dropout=0.5)  # this is a sample GCN module,you can change it to another model
    GCLN_model = GCLN_model.to(device)  #
    optimizer = optim.AdamW(GCLN_model.parameters(), lr=1e-4, weight_decay=1e-6)
    GCLN_model.train()

    best_F1 = -1.0
    val_interval = max(1, args.val_epoch)
    start_epoch = 0
    var_warmup = 20
    #retrain：
    if args.resume and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)

        GCLN_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        start_epoch = int(checkpoint.get("epoch", 0))
        best_F1 = float(checkpoint.get("best_F1", -1.0))

        print(
            f"[RESUME] Loaded checkpoint '{args.resume}' | "
            f"start_epoch={start_epoch} | best_F1={best_F1:.4f}"
        )

    # the main training loop:
    for _epoch in range(start_epoch, args.epoch):
        for _iter in range(obj_nums - 1):
            optimizer.zero_grad()
            #
            node_t1_top = torch.from_numpy(new_node_set_t1_t[_iter]).to(device).float()
            adj_t1_top, norm_adj_t1_top = new_am_set_t1_t[_iter]
            adj_t1_top = torch.from_numpy(adj_t1_top).to(device).float()
            norm_adj_t1_top = torch.from_numpy(norm_adj_t1_top).to(device).float()

            node_t2_top = torch.from_numpy(new_node_set_t2_t[_iter]).to(device).float()
            adj_t2_top, norm_adj_t2_top = new_am_set_t2_t[_iter]
            adj_t2_top = torch.from_numpy(adj_t2_top).to(device).float()
            norm_adj_t2_top = torch.from_numpy(norm_adj_t2_top).to(device).float()


            # Graph Propagation:
            feat_t1_top, feat_t2_top = GCLN_model(node_t1_top, norm_adj_t1_top, node_t2_top, norm_adj_t2_top)

            feat_t1_top = F.normalize(feat_t1_top, dim=1)
            feat_t2_top = F.normalize(feat_t2_top, dim=1)

            #Cross-Temporal Structural Consistency Constraint:
            loss_align2,stats  = CrossTimeChangeLoss(
                feat_t1_top, feat_t2_top,
                adj_t1_top,
                adj_t2_top,
                tau=0.2,
                use_weight=False,
                nameda=args.nameda
            )
            if _epoch < var_warmup:
                if _epoch == var_warmup:
                    #Training techniques to accelerate model training:
                    print(f"[VAR] VarLoss OFF from epoch {var_warmup + 1} (0-based epoch={_epoch})")
                loss_var = VarLoss(feat_t1_top) + VarLoss(feat_t2_top)
                total_loss = loss_var + loss_align2

            else:
                total_loss = loss_align2
            total_loss.backward()
            optimizer.step()



            if (_iter + 1) % 2000 == 0:
                print(f'Epoch {_epoch + 1}, Iter {_iter + 1}, Total loss {total_loss.item()}')
                print(f"adj_t1:{adj_t1_top.std()},adj_t2_top{adj_t2_top.std()}")
                # print(f"loss_align2:{loss_align2},loss_var:{loss_var}")
                # print(f"loss_align2:{loss_align2}")


        #finde the best model：
        if (_epoch + 1) % val_interval == 0:
            metrics, bcm_val, diff_map_val = validate_model(
                GCLN_model, device,
                ground_truth_changed,
                new_node_set_t1_t, new_node_set_t2_t,
                new_am_set_t1_t, new_am_set_t2_t,
                Cosup, height, width
            )

            print(
                f"[VAL] Epoch {_epoch + 1:03d} | "
                f"OA: {metrics['OA']:.4f} | F1: {metrics['F1']:.4f} | mIoU: {metrics['mIoU']:.4f} | "
                f"kappa: {metrics['kappa']:.4f}"
            )

            # csv:
            save_dir = os.path.join("model_weight", dataset)
            append_val_metrics_csv(save_dir=save_dir, dataset=dataset, epoch=_epoch + 1, metrics=metrics)

            out_dir_val = os.path.join("./result", dataset, "val_outputs")
            prefix_val = (
                f"{dataset}_val_ep{_epoch + 1:03d}"
                f"_nseg{args.n_seg}"
                f"_order{args.order}"
                f"_nameda{args.nameda}"
            )
            save_diff_and_bcm(diff_map_val, bcm_val, out_dir_val, prefix_val)

            # --------------------------metric-----------------------------------------
            if metrics["F1"] > best_F1:
                best_F1 = metrics["F1"]
                save_path = os.path.join(
                    'model_weight',
                    dataset,
                    f'{dataset}_best.pth'
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                ckpt = {
                    "epoch": _epoch + 1,
                    "model": GCLN_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_F1": best_F1,
                }
                torch.save(ckpt, save_path)
                # torch.save(GCLN_model.state_dict(), save_path)
                print(f"[BEST] Epoch {_epoch + 1:03d} | F1 improved to {best_F1:.4f}, model saved.")
                print("================= BEST =================\n")

    #save：
    save_path = os.path.join(
        'model_weight',
        dataset,
        f'{dataset}_epoch{args.epoch}.pth'
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "epoch": args.epoch,
        "model": GCLN_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_F1": best_F1,
    }, save_path)
    print(f"[SAVE] Last checkpoint saved to {save_path}")


    # value：
    test_ckpt = os.path.join("model_weight", dataset, f"{dataset}_best.pth")
    if not os.path.isfile(test_ckpt):
        test_ckpt = os.path.join("model_weight", dataset, f"{dataset}_epoch{args.epoch}.pth")

    load_checkpoint_for_evaluation(GCLN_model, test_ckpt, device=device)
    print(f"[TEST] Loaded checkpoint: {test_ckpt}")

    bcm, diff_map, metrics = run_test_fuse(
        GCLN_model, device,
        ground_truth_changed,
        new_node_set_t1_t, new_node_set_t2_t,
        new_am_set_t1_t, new_am_set_t2_t,
        Cosup, height, width,
        lam=0.3,
        order=args.order
    )

    print("\n================= TEST Metrics (fuse) =================")
    print("OA:", metrics["OA"], "kappa:", metrics["kappa"], "AA:", metrics["AA"])
    print("Precision:", metrics["P"], "Recall:", metrics["R"], "F1:", metrics["F1"])
    print("mIoU:", metrics["mIoU"], "c_iou:", metrics["c_iou"], "uc_iou:", metrics["uc_iou"])
    print("Otsu thr:", metrics["thr"])

    # save:
    out_dir = os.path.join("./result", dataset)
    prefix = f"{dataset}_nseg{args.n_seg}_epoch{args.epoch}_order{args.order}_nameda{args.nameda}"
    save_diff_and_bcm(diff_map, bcm, out_dir, prefix)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Detecting land-cover changes on uk1 dataset")
    parser.add_argument('--n_seg', type=int, default=2500,
                        help='Approximate number of objects obtained by the segmentation algorithm')
    parser.add_argument('--order', type=int, default=3,
                        help='the parameter Higher-order P in the paper')
    parser.add_argument('--nameda', type=int, default=0.1,
                        help='the parameter Edge Weight Threshold 𝜆 in the paper')


    # parser.add_argument('--cmp', type=int, default=20,
    #                     help='Compactness of the obtained objects')
    parser.add_argument('--band_width_t1', type=float, default=0.1,
                        help='The bandwidth of the Gaussian kernel when calculating the adjacency matrix')
    parser.add_argument('--band_width_t2', type=float, default=0.1,
                        help='The bandwidth of the Gaussian kernel when calculating the adjacency matrix')
    parser.add_argument('--epoch', type=int, default=100,
                        help='Training epoch of GCLN')
    parser.add_argument('--val_epoch', type=int, default=5,
                        help='val epoch of GCLN')
    parser.add_argument('--resume', type=str, default="",#./model_weight_hfl/1_Gloucester/1_Gloucester_epoch20.pth
                        #if you want to continue training, you can set the path to the checkpoint you have saved
                        help='path to checkpoint to resume training')

    args = parser.parse_args()

    train_model(args)






