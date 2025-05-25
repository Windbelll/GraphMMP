import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from torch_geometric.nn import TransformerConv, GraphConv, GCN2Conv, GCNConv, DenseGraphConv
from torch.utils.data import random_split
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from tqdm import tqdm
from observer import Runtime_Observer
from utils_mamba import MambaLayer, Mamba_node


class Graph_test(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = TransformerConv(1, 4, heads=4, concat=True, edge_dim=1)
        # self.mambalayer = MambaLayer(16, 1, dropout_p = 0.25, aggr='mean')
        self.mambalayer = Mamba_node(16)
        self.conv2 = TransformerConv(16, 1, heads=1, concat=True, edge_dim=1)


        self.classifier = nn.Sequential(
            nn.LayerNorm(78),
            nn.Linear(78, 2)
        )
        # Initialize weights for layers
        self.apply(self._initialize_weights)
        
    def _initialize_weights(self, m):
        if isinstance(m, nn.Linear):
            print(f'layer {m} initialized')
            nn.init.xavier_uniform_(m.weight)  # Xavier initialization
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        
    def forward(self, x, edge_index, edge_attr=None):

        x = self.conv1(x, edge_index, edge_attr)
        x = F.leaky_relu(x)
        x = self.mambalayer(x)
        x = F.leaky_relu(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = F.leaky_relu(x)
        x = x.permute(1, 0)
        x = self.classifier(x)
        return x

    def _print(self, x):
        if self.debug:
            print(x)


from graph_dataset import MyDataset, MyDataset_woMI
if __name__ == '__main__':
    if not os.path.exists(f"./logs"):
        os.makedirs(f"./logs")
    daytime_expname = "0213-random-w1oMI"
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')   
    log_ptr = open("logs/log" + daytime_expname + ".txt", "w")
    kf = KFold(n_splits=5, shuffle=True, random_state=666)
    torch.manual_seed(666)
    for i in range(5):
        dataset = MyDataset(fold=i)
        train_index, test_index = [[t1, t2] for t1, t2 in kf.split(dataset)][i]
        if not os.path.exists("logs/log" + daytime_expname + f"test{i}"):
            os.makedirs("logs/log" + daytime_expname + f"test{i}")
        observer = Runtime_Observer(log_dir="logs/log" + daytime_expname + f"test{i}", device=device, name=daytime_expname, seed=666)

        train_dataset = torch.utils.data.Subset(dataset, train_index)
        test_dataset = torch.utils.data.Subset(dataset, test_index)

        model = Graph_test().to(device)
        optimizer = Adam(model.parameters(), lr=0.001)
        criterion = CrossEntropyLoss()
        num_params = 0
        for p in model.parameters():
            if p.requires_grad:
                num_params += p.numel()
        observer.log("\n===============================================\n")
        observer.log("model parameters: " + str(num_params))
        observer.log("\n===============================================\n")

        log_ptr.write(f"model parameters: {num_params}\n")
    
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
                out = model(x, edge_index, edge_attr)
                loss = criterion(out, y)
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
                    out = model(x, edge_index, edge_attr)
                    loss = criterion(out, y)
                    probabilities = torch.softmax(out, dim=1)
                    _, predictions = torch.max(out, dim=1)
                    confidence_scores = probabilities[0][1]
                    observer.update(predictions, y, confidence_scores)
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

        log_ptr.write(f"\nRunning time: {end_time - start_time:.2f} seconds\n")
        log_ptr.write(observer.get_finish_info())
        