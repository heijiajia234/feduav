import numpy as np
import pandas as pd
import os
import pickle
import re

# 固定颜色映射 - 为五个方法分配特定颜色
METHOD_COLORS = {
    'bs': '#1f77b4',        # 蓝色 - bs cover
    'cover': '#1f77b4',     # 蓝色 - bs cover (备用匹配)
    'FedAvg': '#ff7f0e',    # 橙色 - FedAvg
    'fedavg': '#ff7f0e',    # 橙色 - FedAvg (小写匹配)
    'Fedcsgs': '#2ca02c',   # 绿色 - Fedcsgs
    'fedcsgs': '#2ca02c',   # 绿色 - Fedcsgs (小写匹配)
    'FedMO': '#d62728',     # 红色 - FedMO
    'fedmo': '#d62728',     # 红色 - FedMO (小写匹配)
    'power': '#9467bd',     # 紫色 - power of choice
    'choice': '#9467bd',    # 紫色 - power of choice (备用匹配)
    'powerofchoice': '#9467bd'  # 紫色 - power of choice (连写匹配)
}

def get_method_color(method_name):
    """根据方法名获取对应颜色"""
    method_lower = method_name.lower().replace(' ', '').replace('_', '')
    
    # 直接匹配
    if method_name in METHOD_COLORS:
        return METHOD_COLORS[method_name]
    if method_lower in METHOD_COLORS:
        return METHOD_COLORS[method_lower]
    
    # 模糊匹配
    for key in METHOD_COLORS:
        if key.lower() in method_lower or method_lower in key.lower():
            return METHOD_COLORS[key]
    
    # 默认颜色
    return '#8c564b'  # 棕色作为默认颜色

class FlightEnergyCalculator:
    def __init__(self, k=0.1):
        self.k = k

    def calculate_flight_energy(self, velocities, distances):
        energy_consumption = self.k * (velocities ** 2) * distances
        return energy_consumption

class TrainingProcessEnergyCalculator:
    def __init__(self, filepath):
        self.filepath = filepath
        self.data = pd.read_csv(filepath)
        self.max_round = self.data['轮次'].max() if not self.data.empty else 0

    def get_initial_clients(self, round_num):
        round_data = self.data[self.data['轮次'] == round_num]
        if not round_data.empty:
            return round_data['初始选中客户端数量'].iloc[0]
        return 0

    def calculate_model_energy(self, initial_clients):
        return 540 * 6 * initial_clients

    def calculate_communication_energy(self, initial_clients):
        return 540 * 6 * 2 * initial_clients

def read_drone_positions_from_pkl(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"位置文件 '{filepath}' 不存在。")

    with open(filepath, 'rb') as f:
        simulation_data = pickle.load(f)
    
    trajectories = simulation_data['trajectories']
    
    data = []
    num_timesteps = len(trajectories)
    if num_timesteps == 0:
        return pd.DataFrame(columns=['timestep', 'drone_id', 'x', 'y'])
        
    num_drones = trajectories[0].shape[1]
    
    for t in range(num_timesteps):
        for i in range(num_drones):
            x = trajectories[t][0, i]
            y = trajectories[t][1, i]
            data.append([t, i, x, y])
            
    return pd.DataFrame(data, columns=['timestep', 'drone_id', 'x', 'y'])

def calculate_total_energy(model_energy_file):
    training_energy_calculator = TrainingProcessEnergyCalculator(model_energy_file)
    total_rounds = training_energy_calculator.max_round

    overall_total_model_energy = 0
    overall_total_communication_energy = 0
    cumulative_energies_per_round = []

    for round_num in range(1, total_rounds + 1):
        initial_clients = training_energy_calculator.get_initial_clients(round_num)
        model_energy = training_energy_calculator.calculate_model_energy(initial_clients)
        communication_energy = training_energy_calculator.calculate_communication_energy(initial_clients)

        overall_total_model_energy += model_energy
        overall_total_communication_energy += communication_energy
        
        current_cumulative_energy = overall_total_model_energy + overall_total_communication_energy
        cumulative_energies_per_round.append(current_cumulative_energy)

    return cumulative_energies_per_round



def generate_energy_data(folder_path):
    """
    计算所有方法的平均能耗数据。
    :param folder_path: 包含CSV结果文件的文件夹路径。
    :return: 一个字典，键是方法名，值是平均累积能耗列表。
    """
    print(f"检查文件夹: {folder_path}")
    if not os.path.isdir(folder_path):
        print(f"错误: 文件夹 '{folder_path}' 不存在或不是一个有效的文件夹。")
        return {}
    print("文件夹存在")

    energy_results = {}
    csv_files_found = False

    print(f"开始扫描文件夹: {folder_path}")
    for filename in os.listdir(folder_path):
        if filename.endswith('.csv') and filename.startswith('fl_results_'):
            csv_files_found = True
            base_name = filename.replace('fl_results_', '').replace('.csv', '')
            method_name = re.sub(r'_\d{8}_\d{6}$', '', base_name)
            method_name = re.sub(r'\d+$', '', method_name)
            model_energy_file = os.path.join(folder_path, filename)
            
            print(f"正在计算方法: {method_name} (来自文件: {filename})...")
            cumulative_energies = calculate_total_energy(model_energy_file)
            
            if method_name not in energy_results:
                energy_results[method_name] = []
            energy_results[method_name].append(cumulative_energies)
            print(f"方法 {method_name} 计算完成，共 {len(cumulative_energies)} 轮。\n")

    if not csv_files_found:
        print(f"警告: 在文件夹 '{folder_path}' 中没有找到符合 'fl_results_*.csv' 格式的文件。")
        return {}

    if not energy_results:
        print("警告: 没有计算出任何能耗结果。")
        return {}

    averaged_results = {}
    for method, runs in energy_results.items():
        valid_runs = [run for run in runs if run]
        if not valid_runs:
            print(f"警告: 方法 {method} 没有有效的运行数据，跳过。")
            continue

        min_len = min(len(run) for run in valid_runs)
        trimmed_runs = [run[:min_len] for run in valid_runs]
        averaged_energies = np.mean(trimmed_runs, axis=0).tolist()
        averaged_results[method] = averaged_energies
        print(f"方法 {method} 的平均结果计算完成 (基于 {len(valid_runs)} 次有效运行, 对齐到 {min_len} 轮)。")

    if not averaged_results:
        print("警告: 平均化后没有可用于绘图的数据。")
        return {}
        
    print("\n能耗数据生成完毕。")
    return averaged_results

def main():
    """主函数，执行能耗计算并保存数据。"""
    print("脚本开始执行...")
    folder_path = "c:\\Users\\11210\\Desktop\\aware fl final 五方法\\yuanshi"
    output_folder = 'energy'

    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"已创建文件夹: {output_folder}")

    # 1. 生成能耗数据
    energy_data = generate_energy_data(folder_path)

    if not energy_data:
        print("未能生成能耗数据，脚本终止。")
        return

    # 2. 将每个方法的能耗数据保存到独立的文件中
    for method, data in energy_data.items():
        output_path = os.path.join(output_folder, f"{method}_energy.csv")
        df = pd.DataFrame({'Round': range(1, len(data) + 1), 'Cumulative_Energy': data})
        df.to_csv(output_path, index=False)
        print(f"方法 {method} 的能耗数据已保存到: {output_path}")

    print("\n所有能耗数据处理和保存完成。")

if __name__ == "__main__":
    main()