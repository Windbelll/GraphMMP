import os
import sys
import time
from sklearn.model_selection import KFold
import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops
from tqdm import tqdm

from graph_dataset import MyDataset
import torch.nn.functional as F
import torch.nn as nn
from torch.optim import Adam

from observer import Runtime_Observer


# from mamba_ssm import Mamba2
# class Mambalayer(torch.nn.Module):
#     def __init__(self, in_channels, d_state = 32, d_conv = 8, headdim = 4):
#         super().__init__()
#         expand = int(64 / in_channels)
#         self.mamba = Mamba2(d_model=in_channels, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)
        
#     def forward(self, x):
#         '''
#         x: (B, L, C)
#         '''
#         return self.mamba(x)
    

class MultiHeadAttentionlayer(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model

        self.query_linear = nn.Linear(d_model, d_model)
        self.key_linear = nn.Linear(d_model, d_model)
        self.value_linear = nn.Linear(d_model, d_model)

        self.MHA = nn.MultiheadAttention(d_model, num_heads)

    def forward(self, x):
        '''
        x: (B, L, C)
        '''
        query = self.query_linear(x)
        key = self.key_linear(x)
        value = self.value_linear(x)

        x, _ = self.MHA(query, key, value)
        return x


import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

class MyGNNLayer(MessagePassing):
    def __init__(self, node_in_channels, edge_in_channels, num_nodes, hidden_scale = 16, aggr='mean'):
        super().__init__(aggr=aggr)  # 使用平均聚合
        
        # basic settings
        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        self.hidden_scale = hidden_scale
        self.num_nodes = num_nodes

        # Module Settings
        # self.mamba_node = Mambalayer(in_channels=node_in_channels)  # 用于节点特征的 Mamba 层
        # self.mamba_edge = Mambalayer(in_channels=edge_in_channels)  # 用于边特征的 Mamba 层
        # self.mamba_out = Mambalayer(in_channels=out_channels)       # 输出 Mamba 层
        # self.mamba_inner = Mambalayer(in_channels=3)  # 用于内部计算的 Mamba 层
        self.mamba_node = MultiHeadAttentionlayer(d_model=node_in_channels, num_heads=1)  
        self.mamba_edge = MultiHeadAttentionlayer(d_model=edge_in_channels, num_heads=1) 
        self.mamba_out = MultiHeadAttentionlayer(d_model=node_in_channels, num_heads=1) 
        self.mamba_inner = MultiHeadAttentionlayer(d_model=1, num_heads=1)
        
        # self.lin_edge = nn.Linear(edge_in_channels, hidden_scale)

        self.edge_embed = torch.nn.Embedding((num_nodes + 1) ** 2, hidden_scale)

        self.edge_weight_scale = nn.Linear(hidden_scale, 1)
        self.edge_weight_smooth = nn.Sigmoid()
        self.dropout = nn.Dropout(0.25)
        
        self.classifier = nn.Linear(num_nodes * node_in_channels, 2)

    def forward(self, x, edge_index, edge_attr=None):
        '''
        Args:
            x: (num_nodes, node_in_channels) - 节点特征
            edge_index: (2, num_edges) - 边索引
            edge_attr: (num_edges, edge_in_channels) - 边特征（可选）
        Returns:
            Tensor: 更新后的节点特征
        '''
        src_node, src_edge_attr = x, edge_attr
        # 处理节点特征
        x = x.view(1, -1, self.node_in_channels)
        x = self.mamba_node(x).view(-1, self.node_in_channels)
        x = x + src_node
        # 处理边特征
        # if edge_attr is not None:
        #     edge_attr = edge_attr.view(1, -1, self.node_in_channels)
        #     edge_attr = self.mamba_edge(edge_attr).view(-1, self.edge_in_channels) + src_edge_attr
        
        # 获得位置索引
        edge_ids = edge_index[0, :] * (self.num_nodes + 1) + edge_index[1, :]
        edge_embed = self.edge_embed(edge_ids)

        # 位置索引 ->  自适应权重
        scaled_edge_weight = self.edge_weight_scale(edge_embed)
        scaled_edge_weight_s = self.edge_weight_smooth(scaled_edge_weight)
        # 进行消息传递
        out_x = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=scaled_edge_weight_s)
        # 使用 Mamba 输出层处理最终输出
        out_x = self.mamba_out(out_x.view(1, -1, 1)).view(-1, self.node_in_channels)
        
        _out_x = self.dropout(out_x.view(-1))
        _out_x = self.dropout(_out_x)
        out = self.classifier(_out_x)

        return out, out_x, edge_index, scaled_edge_weight

    def message(self, x_j, edge_attr=None, edge_weight=None):
        '''
        Args:
            x_j: (num_edges, out_channels) - 每条边的源节点特征
            edge_attr: (num_edges, out_channels) - 每条边的边特征
            edge_weight: (num_edges,) - 可学习的自适应边权重
        Returns:
            Tensor: 经过边特征调节后的源节点特征
        '''
        edge_attr = self.dropout(edge_attr)
        if edge_attr is not None:
            x_j = x_j + edge_attr  # 调整节点特征

        # 动态调整边权重
        if edge_weight is not None:
            x_j = x_j * edge_weight.view(-1, 1)
        return x_j
    

    def debug_tensor(self, x):
        print(x.shape)
        print(x)


class GraphMedMamba(nn.Module):
    def __init__(self, num_nodes, node_in_channels=1, edge_in_channels=1, hidden_scale = 15, dropout_p = 0.25, depth = 4):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        self.hidden_scale = hidden_scale
        self.dropout_p = dropout_p

        self.edge_embed = nn.Embedding((num_nodes + 1) ** 2, hidden_scale)
        self.GNNlayers = nn.ModuleList([MambaLayer(node_in_channels=node_in_channels, edge_in_channels=hidden_scale + edge_in_channels) for _ in range(depth)])
        self.activate = nn.LeakyReLU()


        self.drop = nn.Dropout(dropout_p)
        self.lin_edge = nn.Linear(hidden_scale + edge_in_channels, 1)
        self.classifier = nn.Linear(num_nodes * node_in_channels, 2)

        self.apply(self._initialize_weights)
        
    def _initialize_weights(self, m):
        if isinstance(m, nn.Linear):
            print(f'layer {m} initialized')
            nn.init.xavier_uniform_(m.weight)  # Xavier initialization
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, edge_index, edge_attr=None):
        # 获得位置索引
        edge_ids = edge_index[0, :] * (self.num_nodes + 1) + edge_index[1, :]
        edge_embed = self.edge_embed(edge_ids)

        edge_attr_pos = torch.cat([edge_embed, edge_attr], dim=1)

        for layer in self.GNNlayers:
            x, edge_attr_pos = layer(x, edge_index, edge_attr_pos)
            x = self.activate(x)
            
        
        _out_x = self.drop(x.view(-1))
        out = self.classifier(_out_x)
        edge_attr_pos = self.lin_edge(edge_attr_pos)

        return out, x, edge_index, edge_attr_pos

        


class MambaLayer(MessagePassing):
    def __init__(self, node_in_channels, edge_in_channels, dropout_p = 0.25, aggr='mean'):
        super().__init__(aggr=aggr)  # 使用平均聚合
        
        # basic settings
        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        # Module Settings
        # self.mamba_node = Mambalayer(in_channels=node_in_channels)  # 用于节点特征的 Mamba 层
        # self.mamba_edge = Mambalayer(in_channels=edge_in_channels)  # 用于边特征的 Mamba 层
        # self.mamba_out = Mambalayer(in_channels=out_channels)       # 输出 Mamba 层
        # self.mamba_inner = Mambalayer(in_channels=3)  # 用于内部计算的 Mamba 层
        self.mamba_node = MultiHeadAttentionlayer(d_model=node_in_channels, num_heads=1)  
        self.mamba_edge = MultiHeadAttentionlayer(d_model=edge_in_channels, num_heads=1) 
        self.mamba_out = MultiHeadAttentionlayer(d_model=node_in_channels, num_heads=1) 
        self.mamba_inner = MultiHeadAttentionlayer(d_model=1, num_heads=1)
        
        self.lin_node = nn.Linear(edge_in_channels, node_in_channels)
        self.edge_weight_scale = nn.Linear(edge_in_channels, 1)
        self.edge_weight_smooth = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, edge_index, edge_attr=None):
        '''
        Args:
            x: (num_nodes, node_in_channels) - 节点特征
            edge_index: (2, num_edges) - 边索引
            edge_attr: (num_edges, edge_in_channels) - 边特征（可选）
        Returns:
            Tensor: 更新后的节点特征
        '''
        src_node, src_edge_attr = self.dropout(x), self.dropout(edge_attr)
        # 处理节点特征
        x = x.view(1, -1, self.node_in_channels)
        x = self.mamba_node(x).view(-1, self.node_in_channels)
        x = x
        # 处理边特征
        if edge_attr is not None:
            edge_attr = edge_attr.view(1, -1, self.edge_in_channels)
            edge_attr = self.mamba_edge(edge_attr).view(-1, self.edge_in_channels)
        
        # 位置索引 ->  自适应权重
        scaled_edge_weight = self.edge_weight_scale(src_edge_attr)
        scaled_edge_weight_s = self.edge_weight_smooth(scaled_edge_weight)
        # 进行消息传递
        out_x = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=scaled_edge_weight_s)
        out_x = self.lin_node(out_x)
        # 使用 Mamba 输出层处理最终输出
        out_x = self.mamba_out(out_x.view(1, -1, 1)).view(-1, self.node_in_channels)

        return out_x + src_node, edge_attr + src_edge_attr

    def message(self, x_j, edge_attr=None, edge_weight=None):
        '''
        Args:
            x_j: (num_edges, out_channels) - 每条边的源节点特征
            edge_attr: (num_edges, out_channels) - 每条边的边特征
            edge_weight: (num_edges,) - 可学习的自适应边权重
        Returns:
            Tensor: 经过边特征调节后的源节点特征
        '''
        edge_attr = self.dropout(edge_attr)
        if edge_attr is not None:
            x_j = x_j + edge_attr  # 调整节点特征

        # 动态调整边权重
        if edge_weight is not None:
            x_j = x_j * edge_weight.view(-1, 1)
        return x_j
    

    def debug_tensor(self, x):
        print(x.shape)
        print(x)



class EdgeWeightContrastiveLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, node_features, edge_index, edge_weight):
        # 计算边的端点节点特征差异
        src, dst = edge_index
        edge_diff = torch.norm(node_features[src] - node_features[dst], p=2, dim=1)
        # 对比损失：使得边权重与特征相似度相反
        return torch.mean((edge_weight * edge_diff) ** 2)


class EdgeWeightEntropyRegularization(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, edge_weight):
        # 计算边权重的概率分布
        weight_prob = F.softmax(edge_weight, dim=0)
        # 负熵，促使权重分布均匀
        entropy = -torch.sum(weight_prob * torch.log(weight_prob + 1e-10))
        return entropy


class MixLoss(nn.Module):
    def __init__(self, w1 = 0.2, w2 = 0.3):
        super().__init__()
        self.contrastive_loss = EdgeWeightContrastiveLoss()
        self.entropy_reg = EdgeWeightEntropyRegularization()
        self.ce_loss = nn.CrossEntropyLoss()
        self.w1 = w1
        self.w2 = w2
        
    def forward(self, pred, node_features, edge_index, edge_weight, label):
        # 计算对比损失
        contrastive_loss = self.contrastive_loss(node_features, edge_index, edge_weight)
        # 计算熵正则化损失
        entropy_reg_loss = self.entropy_reg(edge_weight)
        # 计算交叉熵损失
        ce_loss = self.ce_loss(pred, label)
        
        return self.w1 * contrastive_loss + self.w2 * entropy_reg_loss + ce_loss
        


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   
    
    kf = KFold(n_splits=5, shuffle=True, random_state=666)
    torch.manual_seed(666)
    for i in range(5):
        dataset = MyDataset(fold=i)
        train_index, test_index = [[t1, t2] for t1, t2 in kf.split(dataset)][i]
        if not os.path.exists(f"debug/test{i}"):
            os.makedirs(f"debug/test{i}")
        observer = Runtime_Observer(log_dir=f"debug/test{i}", device=device, name="debug", seed=666)
    
        train_dataset = torch.utils.data.Subset(dataset, train_index)
        test_dataset = torch.utils.data.Subset(dataset, test_index)

        model = GraphMedMamba(node_in_channels=1, edge_in_channels=1, num_nodes=78).to(device)
        optimizer = Adam(model.parameters(), lr=0.0001)
        criterion = MixLoss()
        num_params = 0
        for p in model.parameters():
            if p.requires_grad:
                num_params += p.numel()
        observer.log("\n===============================================\n")
        observer.log("model parameters: " + str(num_params))
        observer.log("\n===============================================\n")
    
        epochs = 200
        model = model.to(device)
        observer.log("start training\n")
        start_time = time.time()
        for epoch in range(epochs):
            print(f"Epoch: {epoch + 1}/{epochs}")

            observer.reset()
            model.train()
            train_bar = tqdm(train_dataset, leave=True, file=sys.stdout)
            running_loss = test_loss = 0.0
            for i, (x, edge_index, edge_attr, y) in enumerate(train_bar):
                optimizer.zero_grad()
                x, edge_index, edge_attr, y = x[1].to(device), edge_index[1].to(device), edge_attr[1].to(device), y[1].to(device)
                out, out_x, out_edge_index, out_scaled_edge_weight = model(x, edge_index, edge_attr)
                loss = criterion(out.unsqueeze(0), out_x, out_edge_index, out_scaled_edge_weight, y)
                loss.backward()
                optimizer.step()
                # for name, param in model.named_parameters():
                #     print(name, param.grad)
                # exit()
                running_loss += loss.item()
            train_loss = running_loss / len(train_dataset.dataset)
            observer.log(f"Loss: {train_loss:.4f}\n")

            with torch.no_grad():
                model.eval()
                test_bar = tqdm(test_dataset, leave=True, file=sys.stdout)

                for i, (x, edge_index, edge_attr, y) in enumerate(test_bar):
                    x, edge_index, edge_attr, y = x[1].to(device), edge_index[1].to(device), edge_attr[1].to(device), y[1].to(device)
                    out, out_x, out_edge_index, out_scaled_edge_weight = model(x, edge_index, edge_attr)
                    loss = criterion(out.unsqueeze(0), out_x, out_edge_index, out_scaled_edge_weight, y)
                    probabilities = torch.softmax(out, dim=0)
                    _, predictions = torch.max(out, dim=0)
                    confidence_scores = probabilities[predictions]
                    observer.update(predictions.unsqueeze(0), y, confidence_scores.unsqueeze(0))
                    test_loss += loss.item()
                test_loss = test_loss / len(test_dataset.dataset)
                observer.log(f"Test Loss: {test_loss:.4f}\n")

            observer.record_loss(epoch, train_loss, test_loss)
            if observer.excute(epoch):
                print("Early stopping")
                break
        end_time = time.time()
        observer.log(f"\nRunning time: {end_time - start_time:.2f} seconds\n")
        observer.finish()
        