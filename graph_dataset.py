import os
import random
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.data import DataLoader
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


class MyDataset(InMemoryDataset):
    def __init__(self, root = os.path.abspath('.') + '/graphdata', transform=None, 
                 pre_transform=None, fold = 0, groups = [21, 6, 17, 14, 20], mode = "random"):
        self.fold = fold
        self.groups = groups
        self.mode = mode
        super(MyDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        

    @property
    def raw_file_names(self):
        return ['summery_new.txt', 'vision_features']

    @property
    def processed_file_names(self):
        return [f'data{self.fold}.pt']

    def process(self):
        print(os.getcwd())
        print(self.root)
        print(self.raw_paths)
        data_list = []
        summary_path = self.raw_paths[0] #'./graphdata/raw/summery_new.txt'# os.path.join(self.raw_dir, self.raw_file_names[0])
        csv_path = self.raw_paths[1] + f'/vision_features_{self.fold}.csv' # f'./graphdata/raw/vision_features/vision_features_{self.fold}.csv'# os.path.join(self.raw_dir, self.raw_file_names[1], f'vision_features_{self.fold}.csv')
        summery = open(summary_path, 'r')
        titles = summery.readline().split()
        titles = [title.replace('_', ' ') for title in titles]
        df = pd.read_csv(csv_path, header = 0, dtype={'uid': str})
        label_features = {}

        for index, row in df.iterrows():
            label = str(row[0])  
            try:
                features = row[1:21].tolist() 
            except:
                print(f"Debug infos: uid{row[0]} len{len(row)}")
            label_features[label] = features
        
        for item in summery:
            single_data_list = item.split()
            temp = {}
            for i in range(len(single_data_list)):
                try:
                    temp.update({titles[i]: single_data_list[i]})
                except:
                    print(f"Debug infos: uid{single_data_list[0]} titles{len(titles)} len{len(single_data_list)}")
                # print("insert : " + titles[i] + " : " + single_data_list[i])
            uid = temp.pop('uid')
            srcid = temp.pop('srcid')
            label = temp.pop('Outcome')
            _data = [float(x) for x in list(temp.values())]
            # build node features
            x_list = _data[:58] + label_features[uid]
            x_tensor = torch.tensor(x_list, dtype=torch.float).unsqueeze(-1)
            
            # calculate Mutual Information between omics
            mutual_infos = {}
            offset = 0
            for i in range(len(self.groups)):
                _x = _y = x_list[offset : offset + self.groups[i]]
                _x = np.reshape(_x, (-1, 1))
                mutual_info = mutual_info_regression(_x, _y)[0]
                mutual_infos[f"{i}_{i}"] = mutual_info
                
                
            offset = 0
            for i in range(len(self.groups)):
                offset_2 = offset + self.groups[i]
                for j in range(i + 1, len(self.groups)):
                    _x = x_list[offset : offset + self.groups[i]]
                    _y = x_list[offset_2 : offset_2 + self.groups[j]]
                    min_length = min(len(_x), len(_y))
                    _x = np.reshape(_x[:min_length], (-1, 1))
                    mutual_info = mutual_info_regression(_x, _y[:min_length])[0]
                    mutual_infos[f"{i}_{j}"] = mutual_info
                    print(f"Mutual Information between {i} and {j}: {mutual_info}")
                    offset_2 += self.groups[j]
                offset += self.groups[i]
            mutual_infos_smooth = {key: 1 / (1 + np.exp(-value)) for key, value in mutual_infos.items()}
            mutual_infos_smooth = {key: value if value > 0.1 else 0.1 for key, value in mutual_infos_smooth.items()}
            print(f"Mutual Information: {mutual_infos_smooth}")
            # build edge index
            edges = []
            edge_attrs = []
            if self.mode == 'FC':
                for i in range(sum(self.groups)):
                    for j in range(sum(self.groups)):
                        if i != j:
                            edges.append((i, j))
                            edge_attrs.append([0.5])

            elif self.mode == 'random':
            # full connect in one group
                offset = 0
                index = 0
                for num in self.groups:
                    for i in range(num):
                        for j in range(num):
                            if i + offset != j + offset:
                                edges.append((i + offset, j + offset))
                                edge_attrs.append([mutual_infos_smooth[f"{index}_{index}"]])
                    offset += num
                    index += 1
            # random connect between groups
                offset = 0
                for i in range(5):
                    offset_2 = self.groups[i]
                    for j in range(i + 1, 5):
                        for _i in range(self.groups[i]):
                            for _j in range(self.groups[j]):
                                if _i + offset != _j + offset_2 and random.randrange(1, 101, 1) < 5:
                                    edges.append((_i + offset, _j + offset_2))
                                    edge_attrs.append([mutual_infos_smooth[f"{i}_{j}"]])
                                    temp_weight = mutual_infos_smooth[f"{i}_{j}"]
                                    print(f"random add ({_i + offset}, {_j + offset_2}) weight: {temp_weight}")
                        offset_2 += self.groups[j]
                    offset += self.groups[i]
            
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_attrs = torch.tensor(edge_attrs, dtype=torch.float)
            y = torch.tensor(int(label), dtype=torch.long)
            # 创建图数据

            data = Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attrs, y=y)

            # 添加到数据列表
            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class MyDataset_woMI(InMemoryDataset):
    def __init__(self, root = os.path.abspath('.') + '/graphdata', transform=None, 
                 pre_transform=None, fold = 0, groups = [21, 6, 17, 14, 20], mode = "random"):
        self.fold = fold
        self.groups = groups
        self.mode = mode
        super(MyDataset_woMI, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        

    @property
    def raw_file_names(self):
        return ['summery_new.txt', 'vision_features']

    @property
    def processed_file_names(self):
        return [f'data{self.fold}.pt']

    def process(self):
        print(os.getcwd())
        print(self.root)
        print(self.raw_paths)
        data_list = []
        summary_path = self.raw_paths[0] #'./graphdata/raw/summery_new.txt'# os.path.join(self.raw_dir, self.raw_file_names[0])
        csv_path = self.raw_paths[1] + f'/vision_features_{self.fold}.csv' # f'./graphdata/raw/vision_features/vision_features_{self.fold}.csv'# os.path.join(self.raw_dir, self.raw_file_names[1], f'vision_features_{self.fold}.csv')
        summery = open(summary_path, 'r')
        titles = summery.readline().split()
        titles = [title.replace('_', ' ') for title in titles]
        df = pd.read_csv(csv_path, header = 0, dtype={'uid': str})
        label_features = {}

        for index, row in df.iterrows():
            label = str(row[0])  
            try:
                features = row[1:21].tolist() 
            except:
                print(f"Debug infos: uid{row[0]} len{len(row)}")
            label_features[label] = features
        
        for item in summery:
            single_data_list = item.split()
            temp = {}
            for i in range(len(single_data_list)):
                try:
                    temp.update({titles[i]: single_data_list[i]})
                except:
                    print(f"Debug infos: uid{single_data_list[0]} titles{len(titles)} len{len(single_data_list)}")
                # print("insert : " + titles[i] + " : " + single_data_list[i])
            uid = temp.pop('uid')
            srcid = temp.pop('srcid')
            label = temp.pop('Outcome')
            _data = [float(x) for x in list(temp.values())]
            # build node features
            x_list = _data[:58] + label_features[uid]
            x_tensor = torch.tensor(x_list, dtype=torch.float).unsqueeze(-1)
            
            # calculate Mutual Information between omics
            mutual_infos = {}
            offset = 0
            for i in range(len(self.groups)):
                _x = _y = x_list[offset : offset + self.groups[i]]
                _x = np.reshape(_x, (-1, 1))
                mutual_info = mutual_info_regression(_x, _y)[0]
                mutual_infos[f"{i}_{i}"] = mutual_info
                
                
            offset = 0
            for i in range(len(self.groups)):
                offset_2 = offset + self.groups[i]
                for j in range(i + 1, len(self.groups)):
                    _x = x_list[offset : offset + self.groups[i]]
                    _y = x_list[offset_2 : offset_2 + self.groups[j]]
                    min_length = min(len(_x), len(_y))
                    _x = np.reshape(_x[:min_length], (-1, 1))
                    mutual_info = mutual_info_regression(_x, _y[:min_length])[0]
                    mutual_infos[f"{i}_{j}"] = mutual_info
                    print(f"Mutual Information between {i} and {j}: {mutual_info}")
                    offset_2 += self.groups[j]
                offset += self.groups[i]
            mutual_infos_smooth = {key: 1 / (1 + np.exp(-value)) for key, value in mutual_infos.items()}
            mutual_infos_smooth = {key: value if value > 0.1 else 0.1 for key, value in mutual_infos_smooth.items()}
            print(f"Mutual Information: {mutual_infos_smooth}")
            # build edge index
            edges = []
            edge_attrs = []
            if self.mode == 'FC':
                for i in range(sum(self.groups)):
                    for j in range(sum(self.groups)):
                        if i != j:
                            edges.append((i, j))
                            edge_attrs.append([0.5])

            elif self.mode == 'random':
            # full connect in one group
                offset = 0
                index = 0
                for num in self.groups:
                    for i in range(num):
                        for j in range(num):
                            if i + offset != j + offset:
                                edges.append((i + offset, j + offset))
                                edge_attrs.append([1])
                    offset += num
                    index += 1
            # random connect between groups
                offset = 0
                for i in range(5):
                    offset_2 = self.groups[i]
                    for j in range(i + 1, 5):
                        for _i in range(self.groups[i]):
                            for _j in range(self.groups[j]):
                                if _i + offset != _j + offset_2 and random.randrange(1, 101, 1) < 5:
                                    edges.append((_i + offset, _j + offset_2))
                                    edge_attrs.append([1])
                                    temp_weight = mutual_infos_smooth[f"{i}_{j}"]
                                    print(f"random add ({_i + offset}, {_j + offset_2}) weight: {temp_weight}")
                        offset_2 += self.groups[j]
                    offset += self.groups[i]
            
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_attrs = torch.tensor(edge_attrs, dtype=torch.float)
            y = torch.tensor(int(label), dtype=torch.long)
            # 创建图数据

            data = Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attrs, y=y)

            # 添加到数据列表
            data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


def draw_graph(data):
    type_name = ['basic_info', 'blood_test', 'biochemical', 'fat', 'vision']
    type_name_simple = ['CLI', 'SBCC', 'BIO', 'FAT', 'VIS']
    type_num = [21, 6, 17, 14, 20]
    G = nx.Graph()

    # 添加节点
    for i in range(data.num_nodes):
        G.add_node(i, attr=data.x[i])
        
    # 给节点添加 type_name 属性
    type_index = 0
    offset = 0
    for i in range(data.num_nodes):
        if i < offset + type_num[type_index]:
            G.nodes[i]['omic_type'] = type_name[type_index]
        else:
            offset += type_num[type_index]
            type_index += 1
            G.nodes[i]['omic_type'] = type_name[type_index]

    # 添加边
    for i in range(data.num_edges):
        src, dst = data.edge_index[:, i]
        weight = data.edge_attr[i]
        G.add_edge(src.item(), dst.item(), weight=weight.item())

    # 绘制图
    pos = nx.spring_layout(G, k=0.8, iterations=50)  # 设置节点位置
    # Normalize edge weights to a colormap range
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
    norm = mcolors.Normalize(vmin=min(edge_weights), vmax=max(edge_weights), clip=True)
    cmap = plt.cm.viridis  # Using a heatmap-style colormap

    # Drawing nodes with different colors based on omics type
    # for _, data in G.nodes(data=True):
    #     print(_)
    #     print(data)
    colors = [data["omic_type"] for _, data in G.nodes(data=True)]
    color_map = {"basic_info": "skyblue", "blood_test": "orange", "biochemical": "green", "fat": "red", 'vision': 'purple'}
    node_colors = [color_map[omic] for omic in colors]
    # Assign colors to edges based on weight
    edge_colors = [cmap(norm(weight)) for weight in edge_weights]

    # Draw the graph with edge colors based on weight
    fig, ax = plt.subplots(figsize=(8, 6))  # Create figure and axes
    nx.draw(
        G, pos, with_labels=False, node_color=node_colors, edge_color=edge_colors,
        edge_cmap=cmap, edge_vmin=min(edge_weights), edge_vmax=max(edge_weights),
        node_size=100, font_size=3, font_weight="bold", ax=ax  # Pass ax to draw function
    )


    # Add colorbar with ax argument
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Edge Weight (Association Strength)")

    # Show the graph
    plt.title("Multi-Omics Graph with Heatmap-Based Edge Weights")
    plt.savefig('img.png')
    

if __name__ == "__main__":
    dataset = MyDataset()
    data = dataset[0]
    print(data)
    draw_graph(data)
    
