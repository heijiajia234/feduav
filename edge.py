import torch
import copy
import numpy as np
from avg import fedavg, fedrg1
# 丢包处理相关导入已删除

class Edge():
    def __init__(self, id, selection_algorithm='random', init_model=None):
        self.id = id
        self.receiver_buffer = {}
        self.shared_state_dict = init_model.state_dict() if init_model else {}  # 直接使用state_dict，避免deepcopy
        self.sample_registration = {}
        self.sample_num = {}  # 存储客户端样本数量
        self.client_data_registration = {}  # 存储客户端数据信息
        self.radius=125
        self.total_sample = 0
        # 添加位置属性
        self.x = 0
        self.y = 0
        self.range = 125  # 默认通信范围
        # 客户端相关属性
        self.wide=4
        # 选择算法类型
        self.selection_algorithm = selection_algorithm
    def refresh_edgeserver(self):
        self.receiver_buffer.clear()
        #del self.id_registration[:]
        self.sample_registration.clear()
        self.sample_num.clear()
        self.client_data_registration.clear()
        self.total_sample=0
    def receive_from_client(self, client_id, cshared_state_dict, num_sample, client_data=None):
        self.receiver_buffer[client_id] = cshared_state_dict
        self.sample_num[client_id] = num_sample
        
        # 存储客户端数据信息（用于fedrg1聚合）
        if client_data is not None:
            self.client_data_registration[client_id] = client_data
        self.total_sample += num_sample
    def send_to_client(self, client, current_round=None):
        # 将模型直接发送给客户端，同时传递当前轮次信息
        client.receive_from_edge(self.shared_state_dict, current_round)  # 直接传递state_dict
        return None
    def send_to_cloudserver(self, cloud):
        # 准备边缘服务器数据信息
        edge_data = {
            'edge_id': self.id,
            'total_samples': self.total_sample,
            'client_data_list': list(self.client_data_registration.values()) if self.client_data_registration else []
        }
        
        cloud.receive_from_edge(
            edge_id=self.id,
            eshared_state_dict=self.shared_state_dict,  # 直接传递state_dict
            total_sample=self.total_sample,  # 直接传递数值
            edge_data=edge_data
        )
        return None
    def receive_from_cloudserver(self, shared_state_dict):
        self.shared_state_dict = shared_state_dict
        return None
    
    def get_covered_clients(self, mobility):
        """
        从Mobility实例获取当前在该RSU覆盖范围内的客户端ID列表
        
        参数:
            mobility: Mobility实例
        
        返回:
            list: 在该RSU覆盖范围内的客户端ID列表
        """
        if hasattr(mobility, 'zone_client_id') and self.id in mobility.zone_client_id:
            return mobility.zone_client_id[self.id]
        return []
    def aggregate_models(self, clients=None):
        # 聚合模型
        received_dict = list(self.receiver_buffer.values())
        sample_num = list(self.sample_num.values())
        
        aggregated_weights = None
        # 根据选择算法决定聚合方法
        if self.selection_algorithm == 'great':
            # 使用fedrg1聚合算法
            client_ids = list(self.receiver_buffer.keys())
            if clients is not None and len(client_ids) > 0:
                aggregated_weights = fedrg1(w=received_dict, clients=clients, client_ids=client_ids)
            else:
                print("警告: 缺少客户端对象信息，使用fedavg聚合")
                aggregated_weights = fedavg(w=received_dict, s_num=sample_num)
        else:
            # 使用fedavg聚合算法
            aggregated_weights = fedavg(w=received_dict, s_num=sample_num)
        
        # 只有在成功聚合后才更新模型
        if aggregated_weights:
            self.shared_state_dict = aggregated_weights
    
    def send_to_client(self, client, current_round=None):
        """将全局模型发送给客户端"""
        client.receive_from_edge(self.shared_state_dict, current_round)  # 直接传递state_dict