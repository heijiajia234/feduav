import torch
import copy
import numpy as np

def fedavg(w, s_num):
    """
    联邦平均算法实现
    Args:
        w: 模型权重列表
        s_num: 对应的样本数量列表
    Returns:
        聚合后的权重
    """
    # 检查输入列表是否为空
    if len(w) == 0 or len(s_num) == 0:
        print("错误: 权重列表或样本数量列表为空")
        return None
    
    # 检查是否有有效的样本数（大于0）
    valid_indices = [i for i, num in enumerate(s_num) if num > 0]
    if not valid_indices:
        print("错误: 没有有效的样本数")
        return None
    
    # 只使用有效的权重和样本数
    valid_w = [w[i] for i in valid_indices]
    valid_s_num = [s_num[i] for i in valid_indices]
    total_sample_num = sum(valid_s_num)
    # 直接创建权重字典，避免deepcopy
    w_avg = {}
    for k in valid_w[0].keys():
        w_avg[k] = torch.mul(valid_w[0][k], valid_s_num[0]/total_sample_num)
    for i in range(1, len(valid_w)):
        for k in w_avg.keys():
            w_avg[k] += torch.mul(valid_w[i][k], valid_s_num[i]/total_sample_num)
    
    return w_avg
def fedrg1(w, clients, client_ids):
    """
    基于路径稀缺度的联邦聚合算法
    Args:
        w: 模型权重列表
        clients: 客户端对象列表
        client_ids: 参与聚合的客户端ID列表
    Returns:
        聚合后的权重
    """
    # 检查输入列表是否为空
    if len(w) == 0 or len(client_ids) == 0:
        print("错误: 权重列表或客户端ID列表为空")
        return None
    
    # 平滑因子，防止分母为零
    epsilon = 0.01
    
    # 1. 计算全局路径稀缺度
    # 统计所有选择节点中各路径的总访问次数
    global_path_counts = {}
    for client_id in client_ids:
        if client_id < len(clients) and hasattr(clients[client_id], 'path_history') and len(clients[client_id].path_history) > 0:
            # 统计该客户端的路径访问分布
            for region_id in clients[client_id].path_history:
                path_key = str(region_id)  # 将区域ID转换为字符串键
                global_path_counts[path_key] = global_path_counts.get(path_key, 0) + 1
    
    # 计算全局路径稀缺度 S_p = 1 / (N_p + epsilon)
    global_path_scarcity = {}
    for path_key, count in global_path_counts.items():
        global_path_scarcity[path_key] = 1.0 / (count + epsilon)
    
    # 2. 计算每个节点的路径稀缺度权重
    node_weights = []
    for client_id in client_ids:
        if client_id < len(clients) and hasattr(clients[client_id], 'path_history') and len(clients[client_id].path_history) > 0:
            # 统计该客户端的路径访问分布
            client_path_counts = {}
            for region_id in clients[client_id].path_history:
                path_key = str(region_id)
                client_path_counts[path_key] = client_path_counts.get(path_key, 0) + 1
            
            # 计算节点j中第p个路径的访问占比 p_jp
            total_path_visits = sum(client_path_counts.values())
            if total_path_visits == 0:
                node_weights.append(epsilon)  # 避免除零
                continue
            
            # 计算节点包含的路径数量 |P_j|
            num_paths = len(client_path_counts)
            
            # 计算节点路径稀缺度权重
            scarcity_weight = 0.0
            for path_key, count in client_path_counts.items():
                p_jp = count / total_path_visits  # 节点j中第p个路径的访问占比
                s_p = global_path_scarcity.get(path_key, 1.0)  # 第p个路径的全局稀缺度
                scarcity_weight += p_jp * s_p
            
            # 除以路径数进行归一化
            scarcity_weight = scarcity_weight / num_paths if num_paths > 0 else epsilon
            node_weights.append(scarcity_weight)
        else:
            raise ValueError(f"客户端 {client_id} 没有路径信息 (path_history)，无法进行基于路径的聚合")
    
    # 3. 归一化权重
    total_weight = sum(node_weights)
    if total_weight == 0:
        print("错误: 总权重为零")
        return None
    
    normalized_weights = [w / total_weight for w in node_weights]
    
    # 4. 加权聚合模型，避免deepcopy
    w_avg = {}
    
    # 对第一个模型应用权重
    for k in w[0].keys():
        w_avg[k] = torch.mul(w[0][k], normalized_weights[0])
    
    # 累加其他客户端的权重
    for i in range(1, len(w)):
        for k in w_avg.keys():
            w_avg[k] += torch.mul(w[i][k], normalized_weights[i])
    
    return w_avg
def fedtc(w, client_data_list):
    """
    基于路径Jaccard相似度的联邦聚合算法
    
    Args:
        w: 模型权重列表
        client_data_list: 客户端数据信息列表，每个元素包含path_history属性
    
    Returns:
        聚合后的模型权重
    """
    import copy
    
    if not w or len(w) == 0:
        print("错误: 模型权重列表为空")
        return None
    
    if not client_data_list or len(client_data_list) != len(w):
        print("错误: 客户端数据信息与模型数量不匹配")
        return None
    
    # 1. 收集所有局部聚合器的模型和路径信息
    local_path_sets = []
    local_data_sizes = []
    
    for edge_data in client_data_list:
        # edge_data是边缘服务器数据，包含client_data_list字段
        if isinstance(edge_data, dict) and 'client_data_list' in edge_data:
            edge_path_set = set()
            edge_data_size = 0
            
            # 遍历该边缘服务器下的所有客户端数据
            for client_data in edge_data['client_data_list']:
                if isinstance(client_data, dict) and 'path_history' in client_data and client_data['path_history']:
                    # 获取客户端的路径集合并合并到边缘服务器的路径集合中
                    for region_id in client_data['path_history']:
                        path_key = str(region_id)
                        edge_path_set.add(path_key)
                    
                    # 累加客户端的路径访问次数作为数据量
                    edge_data_size += len(client_data['path_history'])
            
            local_path_sets.append(edge_path_set)
            local_data_sizes.append(max(edge_data_size, 1))  # 确保至少为1
        else:
            # 没有有效数据的边缘服务器
            raise ValueError(f"边缘服务器数据缺少client_data_list字段或路径信息不完整")
    
    # 2. 计算全局路径集合
    global_path_set = set()
    for path_set in local_path_sets:
        global_path_set.update(path_set)
    
    # 添加调试信息
    print(f"FedTC调试信息:")
    print(f"  - 边缘服务器数量: {len(client_data_list)}")
    print(f"  - 局部路径集合: {local_path_sets}")
    print(f"  - 局部数据大小: {local_data_sizes}")
    print(f"  - 全局路径集合: {global_path_set}")
    
    if len(global_path_set) == 0:
        raise ValueError("没有找到任何路径信息，无法进行基于路径的Jaccard相似度聚合")
    
    # 3. 计算每个局部聚合器的路径Jaccard相似度
    jaccard_similarities = []
    
    for path_set in local_path_sets:
        if len(path_set) == 0:
            # 没有路径信息的客户端，直接报错
            raise ValueError(f"客户端路径集合为空，无法计算Jaccard相似度")
        else:
            # 计算与全局路径集合的Jaccard相似度
            intersection = len(path_set.intersection(global_path_set))
            union = len(path_set.union(global_path_set))
            jaccard_sim = intersection / union if union > 0 else 0.01
            jaccard_similarities.append(jaccard_sim)
    
    # 4. 基于Jaccard相似度和数据量分配贡献度权重
    contribution_weights = []
    
    for i in range(len(w)):
        # 结合Jaccard相似度和数据量计算权重
        # 权重 = Jaccard相似度 × 数据量
        weight = jaccard_similarities[i] * local_data_sizes[i]
        contribution_weights.append(weight)
    
    # 归一化权重
    total_weight = sum(contribution_weights)
    if total_weight == 0:
        print("错误: 总权重为零，使用平均聚合")
        return fedavg(w, local_data_sizes)
    
    normalized_weights = [w / total_weight for w in contribution_weights]
    
    # 5. 全局服务器进行最终的加权模型聚合，避免deepcopy
    w_avg = {}
    
    # 对第一个模型应用权重
    for k in w[0].keys():
        w_avg[k] = torch.mul(w[0][k], normalized_weights[0])
    
    # 累加其他客户端的加权模型
    for i in range(1, len(w)):
        for k in w_avg.keys():
            w_avg[k] += torch.mul(w[i][k], normalized_weights[i])
    
    return w_avg