import numpy as np
import torch
import argparse
from torchvision import datasets, transforms
import csv
import os
from datetime import datetime
from tqdm import tqdm
import copy
import gc  # 添加垃圾回收模块

import aggregate
from background import Background
from client import SimpleClient, Client
from edge import Edge
from mobility import Mobility
from server import Server
from constrain import select_nodes_with_constraints
from model.mobilenetv3 import MobileNetV3_Large
from utils.model_utils import test_model, preload_test_dataset
from utils.dataset_mapping import preload_all_datasets, load_client_dataset_from_regions

# 全局变量已删除
current_time_step = 0

def parse_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description='分层联邦学习训练框架')
    # 节点选择方法
    parser.add_argument('--node_select', type=str, default='random', 
                        choices=['random', 'MOEA', 'rsu_cover', 'energy', 'acc', 'great', 'test'], 
                        help='节点选择方法')
    
    args = parser.parse_args()
    return args


def print_round_accuracy(round_num, accuracy):
    print(f"轮次 {round_num}: 全局模型准确率 = {accuracy:.2f}%")





def main():
    global current_time_step
    args = parse_args()
    all_rounds_gradients = []
    random_seed = 42
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"fl_results_{args.node_select}_{timestamp}.csv"
    csv_path = os.path.join(".", csv_filename)
    
    # 创建CSV文件并写入表头
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['轮次', '初始选中客户端数量', '最终参与客户端数量', '准确率(%)'])
    
    # 数据集参数配置
    max_time_steps = 950  # 时间步数
    fl_round_interval = 10  # 每10个时间步进行一次联邦学习轮次
    num_clients = 50
    selection_ratio = 0.2
    learning_rate = 0.001  # 学习率
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 初始化模型 - 使用MobileNetV3_Large
    init_model = MobileNetV3_Large(num_classes=20).to(device)
    print(f"初始化MobileNetV3_Large模型，类别数: 20，设备: {device}")
    
    # 预加载所有数据集
    preloaded_datasets = preload_all_datasets(base_dataset_path='./dronetrain')
    preloaded_test_dataset = preload_test_dataset(test_data_path='./drone')

    # ------------------ [DEBUG] 打印数据集样本 ------------------
    import random

    # 检查训练集
    if preloaded_datasets:
        # 随机选择一个区域的数据集进行检查
        random_region = random.choice(list(preloaded_datasets.keys()))
        train_dataset_to_check = preloaded_datasets[random_region]
        if train_dataset_to_check and len(train_dataset_to_check) > 0:
            random_train_idx = random.randint(0, len(train_dataset_to_check) - 1)
            train_img_path, train_label = train_dataset_to_check.samples[random_train_idx]
            print("--- [Debug] 随机训练集样本 ---")
            print(f"  - 文件绝对路径: {os.path.abspath(train_img_path)}")
            print(f"  - 识别到的标签: {train_label}")
            print("---------------------------------")
        else:
            print("--- [Debug] 警告: 选中的训练数据集为空 ---")
    else:
        print("--- [Debug] 警告: 未加载任何训练数据集 ---")

    # 检查测试集
    if preloaded_test_dataset and len(preloaded_test_dataset) > 0:
        random_test_idx = random.randint(0, len(preloaded_test_dataset) - 1)
        test_img_path, test_label = preloaded_test_dataset.samples[random_test_idx]
        print("--- [Debug] 随机测试集样本 ---")
        print(f"  - 文件绝对路径: {os.path.abspath(test_img_path)}")
        print(f"  - 识别到的标签: {test_label}")
        print("---------------------------------")
    else:
        print("--- [Debug] 警告: 测试数据集为空或未加载 ---")
    # ----------------------------------------------------------

    # 初始化背景环境（地图参数）
    map_width = 800
    map_height = 800
    background = Background(width=map_width, height=map_height, seed=42, selection_algorithm=args.node_select, init_model=init_model)
    clients = []
    for i in range(num_clients):
        client = Client(dataset=None, id=i, idx=[], device=device, 
                       ep=None, init_model=init_model, learning_rate=learning_rate)
        clients.append(client)
    mobility = Mobility(background=background, clients=clients, seed=random_seed)
    central_server = Server(init_model=init_model, selection_algorithm=args.node_select)
    total_rounds = 0
    while mobility.current_time_step < max_time_steps:
        mobility.move_clients()
        current_time_step = mobility.current_time_step
        globals()['current_time_step'] = current_time_step
        if current_time_step % fl_round_interval == 0:
            total_rounds += 1
            end_time = current_time_step
            start_time = current_time_step - fl_round_interval
            # 获取所有客户端的路径信息（用于客户端选择）
            client_paths = {}
            for i in range(num_clients):
                regions_visited = mobility.get_client_regions_in_timespan(i, start_time, end_time)
                client_paths[i] = regions_visited
            initial_selected_clients=aggregate.select_all(clients,30)
            final_select = select_nodes_with_constraints(
                clients=clients,
                edges=background.edges,
                mobility=mobility,
                current_time_step=total_rounds,
                selected_clients=initial_selected_clients
            )
            
            # 为被选中的客户端更新数据集
            for client_id in final_select:
                regions = client_paths[client_id]
                if regions:  # 如果客户端访问了区域
                    # 根据访问的区域从预加载的数据集中加载数据
                    client_dataset = load_client_dataset_from_regions(regions, preloaded_datasets)
                    
                    if client_dataset and len(client_dataset) > 0:
                        # 更新客户端的数据集
                        clients[client_id].dataset = client_dataset
                        # 重新创建数据加载器以使用新的动态数据集
                        from torch.utils.data import DataLoader
                        clients[client_id].ldr_train = DataLoader(
                            client_dataset, 
                            batch_size=64, 
                            shuffle=True, 
                            num_workers=4, 
                            pin_memory=True
                        )
                        print(f"选中客户端 {client_id} 访问区域 {regions}，动态数据集已更新，包含 {len(client_dataset)} 个样本。")
                    else:
                        print(f"警告: 客户端 {client_id} 访问了区域 {regions}，但未能加载任何数据。")
                else:
                    print(f"选中客户端 {client_id} 未访问任何区域，跳过数据集更新。")

            for client_id in final_select:
                clients[client_id].receive_from_edge(central_server.shared_state_dict, total_rounds)
            print(f"轮次 {total_rounds}: 模型分发完成！")
            
            # 每个选中的客户端使用其动态映射的数据集进行本地训练
            print(f"轮次 {total_rounds}: 开始客户端本地训练...")
            client_updates = {}
            client_losses = []  # 新添加: 记录当前轮次selected_clients的本地平均损失
            current_round_gradients = {}
            for client_id in final_select:
                client = clients[client_id]
                # 使用客户端的local_update方法进行训练，并保存更新后的模型、本地损失和梯度
                updated_model_state, local_loss, gradients = client.local_update()
                client_updates[client_id] = updated_model_state
                client_losses.append(local_loss)
                current_round_gradients[client_id] = gradients
                print(f"客户端 {client_id} 本地训练完成，平均损失: {local_loss:.4f}")
            all_rounds_gradients.append(current_round_gradients)
            print(f"轮次 {total_rounds}: 客户端训练完成！")
            
            # 根据本地损失从final_select中选择损失最大的10个客户端
            selected_clients = aggregate.fedcsgs(final_select, current_round_gradients)
            
            for edge in background.edges:
                edge.refresh_edgeserver()
            
            # 每个被选择的客户端将模型参数发送到距离最近的RSU
            for client_id in selected_clients:
                client = clients[client_id]
                updated_model_state = client_updates.get(client_id)
                if updated_model_state is None:
                    continue

                # 找到距离最近的RSU
                closest_edge = None
                min_distance = float('inf')
                current_position = mobility.client_positions[:, client_id]
                
                for edge in background.edges:
                    edge_position = np.array([edge.x, edge.y])
                    distance = np.linalg.norm(current_position - edge_position)
                    if distance < min_distance:
                        min_distance = distance
                        closest_edge = edge
                
                if closest_edge is not None:
                    client.send_to_edge(closest_edge, updated_model_state)

            for edge in background.edges:
                if edge.total_sample > 0:
                    edge.aggregate_models(clients=clients) 
            
            central_server.refresh_cloudserver()
            for edge in background.edges:
                if edge.total_sample > 0:  # 只有有收到数据的RSU才发送
                    edge.send_to_cloudserver(central_server)
            
            # 聚合模型并更新全局模型
            new_global_weights = central_server.aggregate()
            if new_global_weights:
                central_server.shared_state_dict = new_global_weights
            
            for edge in background.edges:
                central_server.send_to_edge(edge)
            # 注意：模型分发已在训练前完成，此处不再重复分发

            global_model = MobileNetV3_Large(num_classes=20).to(device)
            global_model.load_state_dict(central_server.shared_state_dict)  # 加载全局模型参数
            accuracy = test_model(global_model, device, preloaded_test_dataset)  # 测试模型准确率
            print_round_accuracy(total_rounds, accuracy)
            
            # 保存结果到CSV文件
            initial_count = len(initial_selected_clients)
            final_count = len(selected_clients)
            
            with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([total_rounds, initial_count, final_count, f"{accuracy:.2f}"])
            
            print(f"轮次 {total_rounds} 结果已保存到CSV: 初始选中={initial_count}, 最终参与={final_count}, 准确率={accuracy:.2f}%")
            
            # 每轮结束后清理内存
            del global_model
            gc.collect()  # 强制垃圾回收
    
    # 程序结束时的总结信息
    print(f"\n联邦学习训练完成！")
    print(f"总轮次: {total_rounds}")
    print(f"结果已保存到: {csv_path}")
    print(f"CSV文件包含每轮的初始选中客户端数量、最终参与客户端数量和准确率信息")

if __name__ == "__main__":
    main()