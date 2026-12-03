import torch
import torch.nn as nn

from .GraphConv import GraphConvolution
import torch.nn.functional as F




#这个就是论文提出的近远依赖图特征学习网络
class GCN(nn.Module):
    def __init__(self, feat, feat1):
        super(GCN, self).__init__()


        self.avg1 = torch.nn.AdaptiveAvgPool1d(1)
        self.GCN_u11 = GraphConvolution(feat, feat1)
        self.GCN_u12 = GraphConvolution(feat1, feat1//2)
        self.GCN_u21 = GraphConvolution(feat1 // 2 +feat1, feat1 // 2)
        self.GCN_u22 = GraphConvolution(feat1 // 2, feat1)
        self.liner1 = nn.Sequential(nn.Linear(feat1 // 2 +feat1,feat1))


    def forward(self, x, adj):

        x11=torch.sigmoid(self.GCN_u11(x,adj))
        x12=torch.sigmoid(self.GCN_u12(x11,adj))
        x12=torch.cat((x11,x12),dim=1)
        l1 = self.liner1(x12)
        
        # Added in response to reviewer feedback: this line was previously omitted in the uploaded version.
        l1 = self.avg1(l1.unsqueeze(-1)).squeeze(-1)
        
        x21=torch.sigmoid(self.GCN_u21(x12,adj))
        x22 =torch.sigmoid( self.GCN_u22(x21, adj))
        x22=torch.sigmoid(x11+x22*l1)
        return x22


class SUGCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(SUGCN, self).__init__()

        self.gcn = GCN(nfeat, nhid)



    def forward(self, x1, adj1,x2,adj2):
        x1=self.gcn(x1,adj1)
        x2 = self.gcn(x2, adj2)
        return x1,x2


class SUGCN_se(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(SUGCN_se, self).__init__()

        self.gcn = GCN(nfeat, nhid)



    def forward(self, x1, adj1):
        x1=self.gcn(x1,adj1)
        x2 = self.gcn(x1, adj1)
        return x2





class CrossSUGCN(nn.Module):
    """
    跨时相大图 GCN：
    输入：X_big (2N, nfeat), norm_A_big (2N, 2N)
    输出：feat_big (2N, nclass)，前 N 行是 T1，后 N 行是 T2
    """
    def __init__(self, nfeat=3, nhid=16, nclass=16, dropout=0.5):
        super(CrossSUGCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclass)
        self.dropout = dropout

    def forward(self, x, adj):
        # x: (2N, nfeat), adj: (2N, 2N)
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x