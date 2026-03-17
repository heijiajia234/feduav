import torch
import copy
import gc  # 添加垃圾回收模块
# 丢包处理相关导入已删除
from avg import fedavg, fedtc


class Server():

    def __init__(self, init_model, selection_algorithm='random'):
        self.receiver_buffer = {}
        self.shared_state_dict = init_model.state_dict()  # 直接使用state_dict，避免deepcopy
        self.id_registration = []
        self.sample_registration = {}
        self.edge_data_registration = {}  # 存储边缘服务器数据信息
        # 选择算法类型
        self.selection_algorithm = selection_algorithm

    def refresh_cloudserver(self):
        self.receiver_buffer.clear()
        del self.id_registration[:]
        self.sample_registration.clear()
        self.edge_data_registration.clear()
        return None

    def receive_from_edge(self, edge_id, eshared_state_dict, total_sample, edge_data=None):
        self.receiver_buffer[edge_id] = eshared_state_dict
        self.sample_registration[edge_id] = total_sample
        
        # 存储边缘服务器数据信息（用于fedtc聚合）
        if edge_data is not None:
            self.edge_data_registration[edge_id] = edge_data
        return None

    def aggregate(self):
        received_dict = [value for key, value in self.receiver_buffer.items() if self.sample_registration[key] > 0]
        sample_num = [snum for snum in self.sample_registration.values() if snum > 0]
        # 检查是否有数据可以聚合
        if len(received_dict) > 0 and len(sample_num) > 0:
            aggregated_weights = None
            # 根据选择算法决定聚合方法
            if self.selection_algorithm == 'great':
                # 使用fedtc聚合算法
                edge_data_list = [self.edge_data_registration.get(edge_id) for edge_id in self.receiver_buffer.keys() if self.sample_registration[edge_id] > 0]
                if all(data is not None for data in edge_data_list):
                    aggregated_weights = fedtc(w=received_dict, client_data_list=edge_data_list)
                else:
                    print("警告: 缺少边缘服务器数据信息，使用fedavg聚合")
                    aggregated_weights = fedavg(w=received_dict, s_num=sample_num)
            else:
                # 使用fedavg聚合算法
                aggregated_weights = fedavg(w=received_dict, s_num=sample_num)
            
            # 只有在成功聚合后才更新模型
            if aggregated_weights:
                self.shared_state_dict = aggregated_weights
        else:
            print("警告: 没有接收到有效的模型数据，跳过聚合操作")
        
        # 聚合完成后清理内存
        del received_dict, sample_num
        gc.collect()  # 强制垃圾回收
        
        return self.shared_state_dict

    def send_to_edge(self, edge):
        edge.receive_from_cloudserver(self.shared_state_dict)  # 直接传递state_dict
        return None