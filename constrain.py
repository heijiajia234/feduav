import numpy as np

# 丢包率计算函数已删除

def check_communication_time_constraint(client_id, client, edges, mobility):
    """
    检查客户端的通信时间约束
    
    参数:
        client_id: 客户端ID
        client: 客户端对象
        edges: RSU边缘服务器列表
        mobility: Mobility实例，包含客户端位置信息
        
    返回:
        tuple: (是否满足约束, 计算RSU, 通信RSU)
    """
    # 计算通信和计算所需的时间步
    computation_time = client.computer
    communication_time = client.communication
    
    # 计算两个关键时间点：
    # 1. 计算完成时间点
    computation_end_time = computation_time
    # 2. 传输完成时间点（计算+通信完成）
    communication_end_time = computation_time + communication_time
    
    # 获取计算完成时客户端所在的RSU
    computation_future_state = mobility.get_future_state(computation_end_time)
    computation_rsu = None
    for edge in edges:
        if computation_future_state.is_in_rsu_coverage(client_id, edge.id):
            computation_rsu = edge
            break
            
    # 如果计算完成时不在任何RSU覆盖范围内，约束不满足
    if computation_rsu is None:
        return False, None, None
        
    # 获取通信完成时客户端所在的RSU
    communication_future_state = mobility.get_future_state(communication_end_time)
    communication_rsu = None
    for edge in edges:
        if communication_future_state.is_in_rsu_coverage(client_id, edge.id):
            communication_rsu = edge
            break
    
    # 如果通信完成时不在任何RSU覆盖范围内，约束不满足
    if communication_rsu is None:
        return False, computation_rsu, None
        
    # 判断计算完成和通信完成时客户端是否在同一个RSU范围内
    if computation_rsu.id == communication_rsu.id:
        return True, computation_rsu, communication_rsu
    else:
        return False, computation_rsu, communication_rsu


def check_rsu_bandwidth_constraint(client, rsu, rsu_allocated_bandwidth):
    """
    检查RSU带宽约束
    
    参数:
        client: 客户端对象
        rsu: RSU对象
        rsu_allocated_bandwidth: RSU已分配带宽字典
        
    返回:
        bool: 是否满足带宽约束
    """
    # 检查RSU是否有足够带宽
    if rsu_allocated_bandwidth[rsu.id] + client.wide <= rsu.wide:
        return True
    else:
        return False


def select_nodes_with_constraints(clients, edges, mobility, current_time_step, selected_clients):
    """
    根据硬性条件筛选适合参与联邦学习的节点
    
    参数:
        clients: 客户端列表
        edges: RSU边缘服务器列表
        mobility: Mobility实例，包含客户端位置信息
        current_time_step: 当前时间步
        selected_clients: 初步选择的客户端ID列表
        
    返回:
        list: 满足条件的客户端ID列表
    """
    # 最终满足条件的客户端列表
    final_selected_clients = []
    
    # 记录每个RSU当前已分配的带宽
    rsu_allocated_bandwidth = {edge.id: 0 for edge in edges}
    time_excluded_clients = []
    rsu_excluded_clients = [] 
    for client_id in selected_clients:
        if client_id >= len(clients):
            continue           
        client = clients[client_id]
        time_constraint_satisfied, computation_rsu, communication_rsu = check_communication_time_constraint(
            client_id, client, edges, mobility
        )
        
        if not time_constraint_satisfied:
            time_excluded_clients.append(client_id)
            continue
        bandwidth_constraint_satisfied = check_rsu_bandwidth_constraint(
            client, computation_rsu, rsu_allocated_bandwidth
        )
        
        if not bandwidth_constraint_satisfied:
            rsu_excluded_clients.append(client_id)
            continue
        rsu_allocated_bandwidth[computation_rsu.id] += client.wide
        final_selected_clients.append(client_id)
    if time_excluded_clients:
        print(f"\n被时间约束排除的无人机（{len(time_excluded_clients)}个）: {sorted(time_excluded_clients)}")
    
    if rsu_excluded_clients:
        print(f"被RSU带宽约束排除的无人机（{len(rsu_excluded_clients)}个）: {sorted(rsu_excluded_clients)}")
    
    return final_selected_clients