import os
import random
import numpy as np
from sklearn.feature_selection import mutual_info_regression
import torch
from torch_geometric.data import Data, InMemoryDataset



class METABRIC(InMemoryDataset):
    def __init__(self, root = os.path.abspath('.') + '/graphdata_metabric', transform=None, 
                 pre_transform=None, fold = 0, groups = [400, 200, 25], mode = "random"):
        self.fold = fold
        self.groups = groups
        self.mode = mode
        super(METABRIC, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        

    @property
    def raw_file_names(self):
        return ['METABRIC_gene_exp_1980.txt', 'METABRIC_cnv_1980.txt','METABRIC_clinical_1980.txt','METABRIC_label_5year_positive491.txt']

    @property
    def processed_file_names(self):
        return [f'data0.pt']

    def process(self):
        print(os.getcwd())
        print(self.root)
        print(self.raw_paths)


        data_list = []

        gene = np.loadtxt(self.raw_paths[0], delimiter=' ')
        cnv = np.loadtxt(self.raw_paths[1], delimiter=' ')
        clinical = np.loadtxt(self.raw_paths[2], delimiter=' ')
        label_list = np.loadtxt(self.raw_paths[3], delimiter=' ').reshape(-1, 1)

        for i in range(label_list.shape[0]):

            label = label_list[i]
            # build node features
            gene_i = gene[i].tolist()
            cnv_i = cnv[i].tolist()
            clinical_i = clinical[i].tolist()
            x_list = gene_i + cnv_i + clinical_i

            # x_list = gene[i] + cnv[i] + clinical[i]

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
                    # print(f"Mutual Information between {i} and {j}: {mutual_info}")
                    offset_2 += self.groups[j]
                offset += self.groups[i]
            mutual_infos_smooth = {key: 1 / (1 + np.exp(-value)) for key, value in mutual_infos.items()}
            mutual_infos_smooth = {key: value if value > 0.1 else 0.1 for key, value in mutual_infos_smooth.items()}
            # print(f"Mutual Information: {mutual_infos_smooth}")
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
                for i in range(3):
                    offset_2 = self.groups[i]
                    for j in range(i + 1, 3):
                        for _i in range(self.groups[i]):
                            for _j in range(self.groups[j]):
                                if _i + offset != _j + offset_2 and random.randrange(1, 101, 1) < 4:
                                    edges.append((_i + offset, _j + offset_2))
                                    edge_attrs.append([mutual_infos_smooth[f"{i}_{j}"]])
                                    temp_weight = mutual_infos_smooth[f"{i}_{j}"]
                                    # print(f"random add ({_i + offset}, {_j + offset_2}) weight: {temp_weight}")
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


class METABRIC_wo_MI(InMemoryDataset):
    def __init__(self, root = os.path.abspath('.') + '/graphdata_metabric', transform=None, 
                 pre_transform=None, fold = 0, groups = [400, 200, 25], mode = "random"):
        self.fold = fold
        self.groups = groups
        self.mode = mode
        super(METABRIC_wo_MI, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        

    @property
    def raw_file_names(self):
        return ['METABRIC_gene_exp_1980.txt', 'METABRIC_cnv_1980.txt','METABRIC_clinical_1980.txt','METABRIC_label_5year_positive491.txt']

    @property
    def processed_file_names(self):
        return [f'data0_nomi.pt']

    def process(self):
        print(os.getcwd())
        print(self.root)
        print(self.raw_paths)


        data_list = []

        gene = np.loadtxt(self.raw_paths[0], delimiter=' ')
        cnv = np.loadtxt(self.raw_paths[1], delimiter=' ')
        clinical = np.loadtxt(self.raw_paths[2], delimiter=' ')
        label_list = np.loadtxt(self.raw_paths[3], delimiter=' ').reshape(-1, 1)

        for i in range(label_list.shape[0]):

            label = label_list[i]
            # build node features
            gene_i = gene[i].tolist()
            cnv_i = cnv[i].tolist()
            clinical_i = clinical[i].tolist()
            x_list = gene_i + cnv_i + clinical_i

            # x_list = gene[i] + cnv[i] + clinical[i]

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
                    # print(f"Mutual Information between {i} and {j}: {mutual_info}")
                    offset_2 += self.groups[j]
                offset += self.groups[i]
            mutual_infos_smooth = {key: 1 / (1 + np.exp(-value)) for key, value in mutual_infos.items()}
            mutual_infos_smooth = {key: value if value > 0.1 else 0.1 for key, value in mutual_infos_smooth.items()}
            # print(f"Mutual Information: {mutual_infos_smooth}")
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
                for i in range(3):
                    offset_2 = self.groups[i]
                    for j in range(i + 1, 3):
                        for _i in range(self.groups[i]):
                            for _j in range(self.groups[j]):
                                if _i + offset != _j + offset_2 and random.randrange(1, 101, 1) < 4:
                                    edges.append((_i + offset, _j + offset_2))
                                    edge_attrs.append([1])
                                    temp_weight = mutual_infos_smooth[f"{i}_{j}"]
                                    # print(f"random add ({_i + offset}, {_j + offset_2}) weight: {temp_weight}")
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




if __name__ == "__main__":
    dataset = METABRIC()
    data = dataset[0]
    print(data)

    