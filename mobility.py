import numpy as np
import copy
import pickle
from pathlib import Path
import os

from background import Background

from predict.enhanced_lstm_predictor import EnhancedLSTMPredictor
from utils.path_planning import AStarPathPlanner, RRTPathPlanner


class Mobility(object):
    def __init__(self, background=None, clients=None, min_distance_factor=0.75, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.background = background
        self.width = background.width  # 地图宽度
        self.height = background.height  # 地图高度
        self.seed = seed
        self.simulation_data = None
        try:
            sim_data_path = Path(r"/tmp/fd/simulation_data/simulation_data_seed42.pkl")
            if sim_data_path.exists():
                with open(sim_data_path, 'rb') as f:
                    self.simulation_data = pickle.load(f)
                print(f"Mobility: 成功加载仿真数据: {sim_data_path}")
            else:
                print(f"Mobility: 警告: 仿真数据文件不存在: {sim_data_path}")
        except Exception as e:
            print(f"Mobility: 加载仿真数据失败: {e}")
        self.clients = clients
        self.num_clients = len(clients)
        self.num_bs = len(background.edges)
        self.velocities = np.array([client.violencity for client in clients])
        self.min_distance_factor = min_distance_factor
        self.start_positions = self.generate_valid_start_positions(self.num_clients)
        self.end_positions = self.generate_valid_destinations(self.num_clients, self.start_positions)
        self.client_positions = copy.deepcopy(self.start_positions)
        self.calculate_directions()
        self.reached_destination = np.zeros(self.num_clients, dtype=bool)
        self.current_destinations = copy.deepcopy(self.end_positions)
        self.destination_history = []
        self.destination_history.append(copy.deepcopy(self.current_destinations))
        self.round_counters = np.zeros(self.num_clients, dtype=int)  # 每个无人机完成的轮次计数
        self.max_rounds = 100  # 最大轮次数，可根据需要调整
        self.path_memory = [[] for _ in range(self.num_clients)]
        self.predicted_paths = [[] for _ in range(self.num_clients)]  # 存储每个客户端的预测路径
        self.prediction_horizon = 50  # 预测未来多少个时间步
        self.path_history = [[] for _ in range(self.num_clients)]
        self.zone_client_id = {i: [] for i in range(self.num_bs)}
        for rsu_id in range(self.num_bs):
            self.zone_client_id[rsu_id] = []
        self.history_length = 10
        try:
            self.path_planner = AStarPathPlanner(grid_size=10, verbose=False)  # 禁用详细输出
        except Exception as e:
            print(f"A*路径规划器初始化失败: {e}")
            try:
                self.path_planner = RRTPathPlanner(step_size=20)  # 备用RRT路径规划器
            except Exception as e:
                print(f"RRT路径规划器初始化失败: {e}")
                self.path_planner = None  # 如果都失败了，使用原始逻辑
        
        # 路径规划相关
        self.planned_paths = {}  # 每个无人机的规划路径
        self.path_indices = {}   # 当前路径点索引
        self.replan_interval = 1  # 缩短重规划间隔为5时间步提高响应
        self.replanning_counters = np.zeros(self.num_clients, dtype=int)  # 重新规划计数器
        
        # 添加当前时间步计数器，用于跟踪系统时间
        self.current_time_step = 0
        
        # 修正仿真数据路径为当前项目路径
        if self.simulation_data is None:
            try:
                current_sim_data_path = Path(r"/tmp/fd/simulation_data/simulation_data_seed42.pkl")
                if current_sim_data_path.exists():
                    with open(current_sim_data_path, 'rb') as f:
                        self.simulation_data = pickle.load(f)
                    print(f"Mobility: 成功加载仿真数据: {current_sim_data_path}")
                else:
                    print(f"Mobility: 警告: 仿真数据文件不存在: {current_sim_data_path}")
            except Exception as e:
                print(f"Mobility: 加载仿真数据失败: {e}")
        
        # RSU滞留时间相关变量
        # 记录客户端在RSU覆盖范围内的进入时间，格式：{client_id: {rsu_id: entry_time}}
        self.rsu_entry_times = {i: {} for i in range(self.num_clients)}
        # 记录每个客户端在每个RSU内的累计滞留时间，格式：{client_id: {rsu_id: total_time}}
        self.rsu_stay_durations = {i: {j: 0 for j in range(self.num_bs)} for i in range(self.num_clients)}
        # 记录每个RSU的客户端访问计数，用于计算平均滞留时间，格式：{rsu_id: visit_count}
        self.rsu_visit_counts = {i: 0 for i in range(self.num_bs)}

        # 初始化轨迹预测器
        self.trajectory_predictor = None
        try:
            # 使用指定的绝对路径
            model_path_abs = r"/tmp/fd/simulation_data/simulation_data_seed42.pkl"

            if not os.path.exists(model_path_abs):
                print(f"警告: 轨迹预测模型文件 {model_path_abs} 不存在。将不使用轨迹预测器，模型将随机初始化。")
                model_path_to_load = None
            else:
                model_path_to_load = model_path_abs

            self.trajectory_predictor = EnhancedLSTMPredictor(
                model_path=model_path_to_load,
                num_nodes=self.num_clients,
                input_dim=4,      # 根据 EnhancedLSTMPredictor 的默认值
                short_horizon=10, # 根据 EnhancedLSTMPredictor 的默认值
                long_horizon=30,  # 根据 EnhancedLSTMPredictor 的默认值
                seq_len=self.history_length, # 与 history_length 一致
                map_width=self.width,
                map_height=self.height
            )
            print(f"轨迹预测器初始化成功。使用的模型路径: {model_path_to_load if model_path_to_load else '无 (随机初始化)'}")
        except Exception as e:
            print(f"轨迹预测器初始化失败: {e}")
            self.trajectory_predictor = None

    def generate_valid_start_positions(self, num_clients):
        """生成不在禁飞区内的起点坐标"""
        # 如果设置了随机种子，基于客户端数量生成一个新的种子
        if self.seed is not None:
            # 使用原始种子和客户端数量生成新种子，确保可重复性
            new_seed = self.seed + 10000
            np.random.seed(new_seed)
            
        start_positions = np.zeros((2, num_clients))
        for i in range(num_clients):
            while True:
                # 随机生成起点坐标 (在0到width/height范围内)
                x = np.random.uniform(0, self.width)
                y = np.random.uniform(0, self.height)

                # 检查是否在禁飞区内
                if not self.is_in_no_fly_zone(np.array([x, y])):
                    start_positions[0, i] = x
                    start_positions[1, i] = y
                    break
        return start_positions

    def generate_valid_destinations(self, num_clients, start_positions):
        """生成不在禁飞区内且与起点有足够距离的目的地坐标"""
        # 如果设置了随机种子，基于客户端数量生成一个新的种子
        if self.seed is not None:
            # 使用原始种子和客户端数量生成新种子，确保可重复性
            new_seed = self.seed + 20000
            np.random.seed(new_seed)
            
        destinations = np.zeros((2, num_clients))
        min_distance = max(self.width, self.height) * self.min_distance_factor  # 最小距离

        for i in range(num_clients):
            attempts = 0
            current_min_distance = min_distance
            
            # 使用完全随机的方式生成目标位置
            while True:
                # 随机生成目的地坐标
                x = np.random.uniform(0, self.width)
                y = np.random.uniform(0, self.height)
                candidate = np.array([x, y])

                # 检查是否在禁飞区内
                if self.is_in_no_fly_zone(candidate):
                    continue

                # 检查与起点的距离是否足够
                start_point = start_positions[:, i]
                dist_to_start = np.linalg.norm(candidate - start_point)

                if dist_to_start >= current_min_distance:
                    destinations[0, i] = x
                    destinations[1, i] = y
                    break

                # 如果尝试次数过多，适当降低距离要求
                attempts += 1
                if attempts > 50:
                    current_min_distance *= 0.9  # 降低距离要求
                    attempts = 0
                    # 如果距离要求已经很低，接受当前位置
                    if current_min_distance < max(self.width, self.height) * 0.2:
                        destinations[0, i] = x
                        destinations[1, i] = y
                        break

        return destinations

    def calculate_directions(self):
        """计算每个无人机从当前位置到目标位置的方向向量"""
        # 计算方向向量
        direction_vectors = self.end_positions - self.client_positions

        # 归一化方向向量
        norms = np.linalg.norm(direction_vectors, axis=0)
        # 避免除以零
        norms[norms == 0] = 1

        # 计算单位方向向量
        self.direction_vectors = direction_vectors / norms

        # 计算速度向量，使用每个无人机的独立速度
        self.client_speeds = np.zeros_like(self.direction_vectors)
        for i in range(self.num_clients):
            self.client_speeds[:, i] = self.direction_vectors[:, i] * self.velocities[i]

    def is_in_no_fly_zone(self, position):
        """检查位置是否在禁飞区内"""
        x, y = position
        for zone in self.background.no_fly_zones:
            if zone['type'] == 'rectangle':
                if (x >= zone['x'] and x <= zone['x'] + zone['width'] and
                    y >= zone['y'] and y <= zone['y'] + zone['height']):
                    return True
        return False

    def _move_with_traditional_method(self, client_idx, time_step):
        """使用传统方法移动无人机（作为备用方法）"""
        # 检查当前位置到目标的距离
        dist_to_target = np.linalg.norm(self.client_positions[:, client_idx] - self.current_destinations[:, client_idx])
        
        # 检查路径是否通畅（无障碍直线路径）
        target_pos = self.current_destinations[:, client_idx]
        current_pos = self.client_positions[:, client_idx]
        
        # 检查是否可以直接飞向目标
        has_clear_path = self._check_clear_path(current_pos, target_pos)
        
        # 如果有清晰直线路径且离目标有一定距离，尝试沿直线飞行
        if has_clear_path and dist_to_target > self.velocities[client_idx] * time_step * 1.5:
            # 获取朝向目标的方向
            to_target = target_pos - current_pos
            direction_to_target = to_target / dist_to_target
            
            # 使用这个方向作为移动方向
            self.direction_vectors[:, client_idx] = direction_to_target
            self.client_speeds[:, client_idx] = direction_to_target * self.velocities[client_idx]
            
            # 沿直线路径移动
            next_position = current_pos + direction_to_target * self.velocities[client_idx] * time_step
            self.client_positions[:, client_idx] = next_position
            
            # 记录方向到历史
            if len(self.path_memory[client_idx]) >= 5:
                self.path_memory[client_idx].pop(0)
            self.path_memory[client_idx].append(direction_to_target)
            return
        
        # 检查是否已经困在某个区域
        stuck_in_place = False
        if len(self.path_history[client_idx]) >= 5:
            # 计算过去几步的总移动距离
            recent_positions = self.path_history[client_idx][-5:]
            total_movement = 0
            for i in range(1, len(recent_positions)):
                total_movement += np.linalg.norm(recent_positions[i] - recent_positions[i-1])
            
            # 如果移动很小，被视为卡住了
            if total_movement < self.velocities[client_idx] * 1.5:
                stuck_in_place = True
        
        # 如果困在局部或已尝试多次无法前进，尝试更大的随机偏移
        if stuck_in_place:
            # 先尝试朝目标方向有较大偏移的方向
            if dist_to_target > 0:
                # 获取目标方向
                to_target = self.current_destinations[:, client_idx] - self.client_positions[:, client_idx]
                direction_to_target = to_target / dist_to_target
                
                # 生成随机方向偏移
                random_offset = np.random.uniform(-1.0, 1.0, 2)
                random_offset = random_offset / np.linalg.norm(random_offset)
                
                # 混合目标方向和随机偏移
                # 当卡住时，给随机性更大的权重
                escape_direction = 0.4 * direction_to_target + 0.6 * random_offset
                escape_direction = escape_direction / np.linalg.norm(escape_direction)
                
                # 使用这个方向尝试移动
                test_position = self.client_positions[:, client_idx] + escape_direction * self.velocities[client_idx] * 1.5 * time_step
                
                # 检查是否可行
                if not self.is_in_no_fly_zone(test_position):
                    # 更新方向和速度
                    self.direction_vectors[:, client_idx] = escape_direction
                    self.client_speeds[:, client_idx] = escape_direction * self.velocities[client_idx]
                    # 更新位置
                    self.client_positions[:, client_idx] = test_position
                    # 更新历史
                    if len(self.path_memory[client_idx]) >= 5:
                        self.path_memory[client_idx].pop(0)
                    self.path_memory[client_idx].append(escape_direction)
                    return
        
        # 标准移动逻辑 - 检查下一步位置是否在禁飞区内
        next_position = self.client_positions[:, client_idx] + self.client_speeds[:, client_idx] * time_step
        is_in_no_fly = self.is_in_no_fly_zone(next_position)
        
        # 如果下一步位置在禁飞区内，寻找绕行路径
        if is_in_no_fly:
            new_direction = self.find_detour_direction(client_idx)
            if new_direction is not None:
                # 更新方向
                self.direction_vectors[:, client_idx] = new_direction
                # 更新速度
                self.client_speeds[:, client_idx] = new_direction * self.velocities[client_idx]
                # 记录路径历史
                if len(self.path_memory[client_idx]) >= 5:
                    self.path_memory[client_idx].pop(0)
                self.path_memory[client_idx].append(new_direction)
            # 使用新方向更新下一步位置
            next_position = self.client_positions[:, client_idx] + self.client_speeds[:, client_idx] * time_step
        
        # 如果新位置仍在禁飞区内（可能发生在复杂环境中），采取紧急避让措施
        if self.is_in_no_fly_zone(next_position):
            # 尝试多个方向的小步移动，寻找安全区域
            for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
                test_direction = np.array([np.cos(angle), np.sin(angle)])
                test_position = self.client_positions[:, client_idx] + test_direction * self.velocities[client_idx] * 0.5 * time_step
                
                if not self.is_in_no_fly_zone(test_position):
                    # 找到安全位置，更新
                    next_position = test_position
                    self.direction_vectors[:, client_idx] = test_direction
                    self.client_speeds[:, client_idx] = test_direction * self.velocities[client_idx]
                    break
        
        # 应用一些平滑处理，避免急剧转向
        if len(self.path_memory[client_idx]) > 0 and not is_in_no_fly:
            last_direction = self.path_memory[client_idx][-1]
            current_direction = self.direction_vectors[:, client_idx]
            
            # 如果方向变化很大，适度平滑
            dot_product = np.dot(last_direction, current_direction)
            if dot_product < 0.7:  # 角度变化大于约45度
                # 混合上一个方向和当前方向，更偏向上一个方向以增强平滑性
                smooth_direction = 0.4 * last_direction + 0.6 * current_direction
                smooth_direction = smooth_direction / np.linalg.norm(smooth_direction)
                
                # 检查平滑后的方向是否会导致进入禁飞区
                test_position = self.client_positions[:, client_idx] + smooth_direction * self.velocities[client_idx] * time_step
                if not self.is_in_no_fly_zone(test_position):
                    # 更新为平滑的方向和位置
                    self.direction_vectors[:, client_idx] = smooth_direction
                    self.client_speeds[:, client_idx] = smooth_direction * self.velocities[client_idx]
                    next_position = test_position
        
        # 最终更新位置
        self.client_positions[:, client_idx] = next_position
        
    def _check_clear_path(self, start, end):
        """检查从起点到终点的直线路径是否通畅（没有禁飞区）"""
        # 计算方向和距离
        direction = end - start
        distance = np.linalg.norm(direction)
        if distance < 1e-6:
            return True  # 起点和终点几乎重合
            
        direction = direction / distance
        
        # 沿直线路径每隔一段距离检查一个点
        step_size = 10  # 每10单位距离检查一次
        num_steps = int(distance / step_size) + 1
        
        for i in range(1, num_steps):  # 跳过起点
            t = i * step_size / distance  # 插值系数，范围0-1
            if t >= 1.0:  # 到达终点
                break
                
            check_point = start + t * (end - start)
            if self.is_in_no_fly_zone(check_point):
                return False  # 发现阻碍
                
        # 最后检查终点
        return not self.is_in_no_fly_zone(end)
    
    def find_detour_direction(self, client_idx):
        """找到绕过禁飞区的方向，使用更智能的路径规划"""
        position = self.client_positions[:, client_idx]
        direction = self.direction_vectors[:, client_idx]
        target = self.current_destinations[:, client_idx]  # 使用当前目标而不是end_positions
        
        # 计算到目标的向量和距离
        to_target = target - position
        dist_to_target = np.linalg.norm(to_target)
        
        # 首先检查是否可以直接飞向目标
        if dist_to_target > 0:
            direction_to_target = to_target / dist_to_target
            
            # 检查直线路径是否可行
            if self._check_clear_path(position, target):
                # 可以直接飞向目标，进行方向平滑处理
                if len(self.path_memory[client_idx]) > 0:
                    last_dir = self.path_memory[client_idx][-1]
                    # 计算当前方向与目标方向的夹角
                    dot_product = np.dot(last_dir, direction_to_target)
                    
                    if dot_product < 0.9:  # 有一定角度变化
                        # 进行平滑过渡，但强烈偏向目标方向
                        smooth_direction = 0.3 * last_dir + 0.7 * direction_to_target
                        smooth_direction = smooth_direction / np.linalg.norm(smooth_direction)
                        return smooth_direction
                
                # 如果没有历史方向或方向变化很小，直接返回目标方向
                return direction_to_target
        
        # 检查是否已经困在局部区域或出现震荡
        is_stuck = False
        oscillation_detected = False
        movement_threshold = self.velocities[client_idx] * 0.5  # 半个速度作为阈值
        
        # 检测移动停滞
        if len(self.path_history[client_idx]) >= 5:
            # 计算最近几次移动的平均位移
            recent_positions = self.path_history[client_idx][-5:]
            total_distance = 0
            for i in range(1, len(recent_positions)):
                total_distance += np.linalg.norm(recent_positions[i] - recent_positions[i-1])
            avg_movement = total_distance / 4  # 4段路径
            
            if avg_movement < movement_threshold:
                is_stuck = True
            
            # 检测震荡
            if len(self.path_memory[client_idx]) >= 4:
                last_dirs = self.path_memory[client_idx][-4:]
                dot_products = [np.dot(last_dirs[i], last_dirs[i+1]) for i in range(len(last_dirs)-1)]
                # 如果连续方向点积为负，表示方向反复变化
                if sum(d < 0 for d in dot_products) >= 2:
                    oscillation_detected = True

        # 如果检测到困在局部或震荡，使用更激进的策略
        if is_stuck or oscillation_detected:
            # 随机选择一个方向，但偏向目标方向
            if dist_to_target > 0:
                # 目标方向加上大幅度随机偏移
                direction_to_target = to_target / dist_to_target
                random_offset = np.random.uniform(-1.5, 1.5, 2)  # 大幅度随机偏移
                random_offset = random_offset / np.linalg.norm(random_offset)
                
                # 使用目标方向和随机偏移的加权组合
                target_weight = 0.6  # 偏向目标
                new_direction = target_weight * direction_to_target + (1 - target_weight) * random_offset
                new_direction = new_direction / np.linalg.norm(new_direction)
                
                # 检查这个方向是否会进入禁飞区
                test_position = position + new_direction * 20
                if not self.is_in_no_fly_zone(test_position):
                    # 更新路径历史记录
                    if len(self.path_memory[client_idx]) > 5:
                        self.path_memory[client_idx].pop(0)
                    self.path_memory[client_idx].append(new_direction)
                    return new_direction

        # 尝试多个可能的绕行方向，优先选择更接近目标方向的路径
        # 减少可能的角度选项，更侧重于保持直线运动
        angles = [np.pi / 36, -np.pi / 36,  # 5度
                  np.pi / 24, -np.pi / 24,  # 7.5度
                  np.pi / 18, -np.pi / 18,  # 10度
                  np.pi / 12, -np.pi / 12,  # 15度
                  np.pi / 9, -np.pi / 9,    # 20度
                  np.pi / 6, -np.pi / 6,    # 30度
                  np.pi / 4, -np.pi / 4]    # 45度
        # 移除更大角度的选项，以促进更直线的路径

        best_direction = None
        best_score = -float('inf')

        # 如果目标距离足够近，增加直接朝向目标的权重
        direct_to_target_weight = max(0.0, 1.0 - dist_to_target / 200)  # 距离小于200时开始增加权重

        for angle in angles:
            # 旋转方向向量
            cos_angle = np.cos(angle)
            sin_angle = np.sin(angle)
            rotated_direction = np.array([
                direction[0] * cos_angle - direction[1] * sin_angle,
                direction[0] * sin_angle + direction[1] * cos_angle
            ])

            # 检查新方向是否会进入禁飞区 - 增加探测距离
            probe_distance = 20  # 增加探测距离，可以看得更远
            test_position = position + rotated_direction * probe_distance
            
            if not self.is_in_no_fly_zone(test_position):
                # 计算这个方向与目标方向的夹角余弦值（越接近1越好）
                if dist_to_target > 0:
                    direction_to_target = to_target / dist_to_target
                    alignment = np.dot(rotated_direction, direction_to_target)

                    # 考虑路径历史，避免来回震荡 - 增强历史影响
                    history_penalty = 0
                    if len(self.path_memory[client_idx]) >= 2:
                        last_dir = self.path_memory[client_idx][-1]
                        prev_dir = self.path_memory[client_idx][-2]
                        
                        # 如果新方向与最近两次方向形成震荡，大幅增加惩罚
                        if np.dot(rotated_direction, last_dir) < 0 and np.dot(last_dir, prev_dir) < 0:
                            history_penalty = -1.5  # 进一步增加震荡惩罚，几乎杜绝震荡
                            
                        # 如果新方向与上一次方向接近，增加平滑度奖励
                        elif np.dot(rotated_direction, last_dir) > 0.85:  # 更严格的阈值
                            history_penalty = 0.7  # 更高的平滑度奖励
                        
                        # 如果新方向与上一次方向基本一致，进一步增加奖励
                        elif np.dot(rotated_direction, last_dir) > 0.95:  # 夹角非常小
                            history_penalty = 1.0  # 最高奖励保持方向，极大减少抖动

                    # 计算与目标的距离因子，距离越近越倾向于直接朝向目标
                    distance_factor = max(0.0, 1.0 - dist_to_target / 300)  # 距离小于300时开始考虑

                    # 计算角度变化的平滑度因子
                    angle_change = np.abs(angle)  # 当前旋转角度
                    smoothness_factor = max(0.0, 1.0 - angle_change / np.pi)  # 角度越小越好
                    
                    # 增强平滑度权重
                    smoothness_weight = 1.0  # 进一步增加平滑度的权重

                    # 综合评分：方向对齐度 + 历史惩罚 + 距离因子 + 平滑度
                    # 当距离目标较近时，增加对目标方向的权重
                    score = (alignment * (1.0 + direct_to_target_weight) +
                             history_penalty +
                             distance_factor * 0.6 +
                             smoothness_factor * smoothness_weight)

                    if score > best_score:
                        best_score = score
                        best_direction = rotated_direction

        # 如果找到了可行方向，记录到路径历史
        if best_direction is not None:
            if len(self.path_memory[client_idx]) > 5:  # 只保留最近的几个方向
                self.path_memory[client_idx].pop(0)
            self.path_memory[client_idx].append(best_direction)
            return best_direction

        # 如果所有方向都不行，尝试更大角度的转向
        for angle in [2 * np.pi / 3, -2 * np.pi / 3,  # 120度
                      3 * np.pi / 4, -3 * np.pi / 4,  # 135度
                      5 * np.pi / 6, -5 * np.pi / 6,  # 150度
                      7 * np.pi / 8, -7 * np.pi / 8,  # 157.5度
                      np.pi]:  # 180度
            cos_angle = np.cos(angle)
            sin_angle = np.sin(angle)
            rotated_direction = np.array([
                direction[0] * cos_angle - direction[1] * sin_angle,
                direction[0] * sin_angle + direction[1] * cos_angle
            ])

            # 使用更长的探测距离
            test_position = position + rotated_direction * 25
            if not self.is_in_no_fly_zone(test_position):
                if len(self.path_memory[client_idx]) > 5:
                    self.path_memory[client_idx].pop(0)
                self.path_memory[client_idx].append(rotated_direction)
                return rotated_direction

        # 如果实在找不到方向，使用更加激进的随机方向
        # 优先朝目标大致方向的随机扰动，而不是完全随机
        if dist_to_target > 0:
            direction_to_target = to_target / dist_to_target
            # 在目标方向的基础上增加大的随机扰动
            random_offset = np.random.uniform(-1.0, 1.0, 2)
            random_direction = direction_to_target + random_offset
            random_direction = random_direction / np.linalg.norm(random_direction)
        else:
            # 完全随机方向，仅在极少数情况下使用
            random_angle = np.random.uniform(0, 2 * np.pi)
            random_direction = np.array([np.cos(random_angle), np.sin(random_angle)])

        if len(self.path_memory[client_idx]) > 5:
            self.path_memory[client_idx].pop(0)
        self.path_memory[client_idx].append(random_direction)

        return random_direction

    def _update_zone_clients(self):
        """更新每个RSU覆盖区域的客户端列表"""
        # 获取上一个时间步的RSU覆盖情况
        previous_zone_clients = copy.deepcopy(self.zone_client_id)
        
        # 清空原有映射
        self.zone_client_id = {i: [] for i in range(self.num_bs)}

        # 遍历所有客户端
        for client_idx in range(self.num_clients):
            position = self.client_positions[:, client_idx]
            
            # 记录客户端当前所在的RSU
            current_rsu_coverage = []

            # 检查客户端所在的RSU覆盖区域
            for rsu_idx in range(self.num_bs):
                rsu_pos = self.background.edges[rsu_idx]
                if np.linalg.norm(position - np.array([rsu_pos.x, rsu_pos.y])) <= rsu_pos.range:
                    # 添加到当前RSU覆盖列表
                    self.zone_client_id[rsu_idx].append(client_idx)
                    current_rsu_coverage.append(rsu_idx)
                    
                    # 如果是新进入该RSU覆盖范围，记录进入时间
                    if client_idx not in previous_zone_clients.get(rsu_idx, []):
                        self.rsu_entry_times[client_idx][rsu_idx] = self.current_time_step
                        self.rsu_visit_counts[rsu_idx] += 1
            
            # 检查客户端是否离开了某些RSU覆盖范围
            for rsu_idx in range(self.num_bs):
                # 如果之前在该RSU覆盖范围内，但现在不在
                if client_idx in previous_zone_clients.get(rsu_idx, []) and rsu_idx not in current_rsu_coverage:
                    # 计算在该RSU内停留的时间
                    if rsu_idx in self.rsu_entry_times[client_idx]:
                        entry_time = self.rsu_entry_times[client_idx][rsu_idx]
                        stay_duration = self.current_time_step - entry_time
                        
                        # 更新滞留时间记录
                        if rsu_idx not in self.rsu_stay_durations[client_idx]:
                            self.rsu_stay_durations[client_idx][rsu_idx] = 0
                        self.rsu_stay_durations[client_idx][rsu_idx] += stay_duration
                        
                        # 清除进入时间记录
                        del self.rsu_entry_times[client_idx][rsu_idx]

    def is_in_rsu_coverage(self, client_idx, rsu_idx=None):
        """检查客户端是否在RSU覆盖范围内"""
        client_pos = self.client_positions[:, client_idx]
        
        if rsu_idx is not None:
            # 检查指定RSU
            edge = self.background.edges[rsu_idx]
            dist = np.linalg.norm(client_pos - np.array([edge.x, edge.y]))
            return dist <= edge.range
        else:
            # 检查所有RSU并返回在覆盖范围内的RSU列表
            in_range_rsus = []
            for i, edge in enumerate(self.background.edges):
                dist = np.linalg.norm(client_pos - np.array([edge.x, edge.y]))
                if dist <= edge.range:
                    in_range_rsus.append(i)
            return in_range_rsus

    def get_future_state(self, future_steps):
        """
        预测未来某个时间步的客户端状态
        优化版本：从预计算数据中读取而不是实时计算
        
        参数:
            future_steps: 未来的时间步数
        
        返回:
            Mobility对象的副本，代表未来状态
        """
        # 如果有预计算数据，直接从中读取
        if self.simulation_data is not None:
            target_time_step = int(self.current_time_step + future_steps)
            trajectories = self.simulation_data['trajectories']
            
            # 确保不超出轨迹数据范围
            if target_time_step < len(trajectories):
                # 创建当前状态的浅拷贝（只拷贝必要的属性）
                future_state = copy.copy(self)
                
                # 直接设置未来位置
                future_state.client_positions = trajectories[target_time_step].copy()
                future_state.current_time_step = target_time_step
                return future_state
            else:
                print(f"Mobility: 警告: 目标时间步 {target_time_step} 超出预计算数据范围 {len(trajectories)}")
        
        # 如果没有预计算数据或超出范围，回退到原始方法
        print(f"Mobility: 回退到实时计算模式")
        # 创建当前状态的深拷贝
        future_state = copy.deepcopy(self)
        
        # 将future_steps设置为相对于当前时间步的未来时间点
        target_time_step = self.current_time_step + future_steps
        
        # 将future_steps转换为整数，因为range函数需要整数参数
        future_steps_int = int(future_steps)
        
        # 模拟未来时间步的移动，确保时间步也被正确更新
        for _ in range(future_steps_int):
            future_state.move_clients_without_time_update(time_step=1)
            
        # 设置未来状态的时间步
        future_state.current_time_step = target_time_step
            
        return future_state
    
    def get_client_regions_in_timespan(self, client_id, start_time, end_time):
        """
        获取客户端在指定时间段内经过的区域编号
        
        参数:
            client_id: 客户端ID
            start_time: 开始时间步
            end_time: 结束时间步
        
        返回:
            list: 客户端在时间段内经过的区域编号列表（去重且按时间顺序）
        """
        if self.simulation_data is None:
            print("警告: 没有仿真数据，无法获取轨迹信息")
            return []
        
        if 'trajectories' not in self.simulation_data:
            print("警告: 仿真数据中没有轨迹信息")
            return []
        
        trajectories = self.simulation_data['trajectories']
        
        # 验证时间范围
        if start_time < 0 or end_time >= len(trajectories) or start_time > end_time:
            print(f"警告: 时间范围无效 - 开始时间: {start_time}, 结束时间: {end_time}, 轨迹长度: {len(trajectories)}")
            return []
        
        # 验证客户端ID
        if len(trajectories) > 0 and client_id >= trajectories[0].shape[1]:
            print(f"警告: 客户端ID {client_id} 超出范围，最大客户端数: {trajectories[0].shape[1]}")
            return []
        
        regions_visited = []
        
        # 遍历时间段内的每个时间步
        for time_step in range(start_time, end_time + 1):
            # 获取客户端在该时间步的位置
            client_position = trajectories[time_step][:, client_id]  # [x, y]
            x, y = client_position[0], client_position[1]
            
            # 根据位置计算区域编号（基于5x2网格）
            region_id = self._get_region_by_position(x, y)
            
            # 如果区域有效且不在已访问列表中，添加到列表
            if region_id is not None and (not regions_visited or regions_visited[-1] != region_id):
                regions_visited.append(region_id)
        
        return regions_visited
    
    def _get_region_by_position(self, x, y):
        """
        根据坐标获取区域编号
        
        参数:
            x: x坐标
            y: y坐标
        
        返回:
            int: 区域编号 (0-9)，如果坐标超出范围则返回None
        """
        # 检查坐标是否在地图范围内
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return None
        
        # 5x2网格布局，创建10个地域
        grid_x = 5
        grid_y = 2
        
        region_width = self.width / grid_x
        region_height = self.height / grid_y
        
        # 计算网格索引
        grid_col = int(x // region_width)
        grid_row = int(y // region_height)
        
        # 确保索引在有效范围内
        grid_col = min(grid_col, grid_x - 1)
        grid_row = min(grid_row, grid_y - 1)
        
        # 计算区域ID (0-9)
        region_id = grid_row * grid_x + grid_col
        
        return region_id
        
    def move_clients_without_time_update(self, time_step=1):
        """
        在一个时间步长内移动所有客户端，但不更新时间步计数器
        用于模拟未来状态时使用
        
        参数:
            time_step: 时间步长，默认为1
            
        返回:
            上一步位置矩阵
        """
        # 复用move_clients中的移动逻辑，但不更新时间步
        last_positions = copy.deepcopy(self.client_positions)
        
        # 保存当前目标位置到历史记录
        if len(self.destination_history) < 1000:  # 限制历史记录长度
            self.destination_history.append(copy.deepcopy(self.current_destinations))
        
        # 对每个客户端进行移动
        for i in range(self.num_clients):
            # 如果已到达目的地，生成新的目标位置并开始新一轮飞行
            if self.reached_destination[i]:
                # 增加轮次计数
                self.round_counters[i] += 1
                
                # 如果未到达最大轮次数，生成新的目标位置
                if self.round_counters[i] < self.max_rounds:
                    # 生成新的目标位置
                    new_destination = self.generate_valid_new_destination(i)
                    self.current_destinations[:, i] = new_destination
                    
                    # 重置到达标志
                    self.reached_destination[i] = False
                    
                    # 重新计算方向和速度
                    direction = new_destination - self.client_positions[:, i]
                    distance = np.linalg.norm(direction)
                    if distance > 0:
                        direction = direction / distance
                        self.direction_vectors[:, i] = direction
                        self.client_speeds[:, i] = direction * self.velocities[i]
                        
                        # 清除之前的规划路径
                        if i in self.planned_paths:
                            del self.planned_paths[i]
                        if i in self.path_indices:
                            del self.path_indices[i]
                        
                        # 重置重规划计数器
                        self.replanning_counters[i] = 0
                    
                    # 继续执行移动逻辑
                else:
                    # 已达到最大轮次，无人机保持当前位置不动
                    continue
            
            # 检查与目标的距离
            distance_to_target = np.linalg.norm(self.client_positions[:, i] - self.current_destinations[:, i])
            
            # 如果距离小于移动距离，直接到达目标
            step_distance = self.velocities[i] * time_step
            if distance_to_target <= step_distance:
                self.client_positions[:, i] = self.current_destinations[:, i]
                self.reached_destination[i] = True
                continue
            
            # 使用高级路径规划算法
            if self.path_planner is not None:
                # 检查是否需要规划或重新规划路径
                should_plan = False
                
                # 情况1: 如果没有规划路径
                if i not in self.planned_paths:
                    should_plan = True
                # 情况2: 如果重规划计数器到达阈值
                elif self.replanning_counters[i] >= self.replan_interval:
                    should_plan = True
                # 情况3: 如果当前路径点已经接近终点
                elif i in self.planned_paths and i in self.path_indices:
                    path = self.planned_paths[i]
                    idx = self.path_indices[i]
                    if idx >= len(path) - 2:  # 只剩1-2个点了
                        should_plan = True
                # 情况4: 如果无人机偏离了规划路径太远
                elif i in self.planned_paths and len(self.planned_paths[i]) > 0:
                    current_pos = self.client_positions[:, i]
                    path = self.planned_paths[i]
                    idx = self.path_indices.get(i, 0)
                    # 检查是否偏离当前路径点太远
                    if idx < len(path):
                        next_waypoint = path[idx]
                        dist_to_waypoint = np.linalg.norm(current_pos - next_waypoint)
                        # 如果偏离路径点距离超过两步距离，重新规划
                        if dist_to_waypoint > 2 * step_distance:
                            should_plan = True
                
                # 路径规划
                if should_plan:
                    # 重置计数器
                    self.replanning_counters[i] = 0
                    
                    # 获取当前位置和目标
                    current_pos = self.client_positions[:, i]
                    target_pos = self.current_destinations[:, i]
                    
                    # 使用A*算法规划路径
                    try:
                        # 减少日志输出，只在出现问题时打印
                        # print(f"为无人机 {i} 规划路径: {current_pos} -> {target_pos}")
                        path = self.path_planner.find_path(
                            current_pos, target_pos, 
                            self.width, self.height,
                            self.background.no_fly_zones,
                            safety_distance=2  # 安全距离
                        )
                        
                        # 平滑路径
                        if path is not None and len(path) > 2:
                            path = self.path_planner.smooth_path(
                                path, 
                                self.background.no_fly_zones,
                                smoothing_factor=0.2,
                                iterations=3
                            )
                            
                            # 检查路径的有效性
                            if path is not None and len(path) >= 2:
                                # 如果路径长度超过100个点，简化一下
                                if len(path) > 100:
                                    # 简化路径，只保留第i个点，其中i是path长度的1/50
                                    simplify_factor = max(1, len(path) // 50)
                                    simplified_path = [path[0]]  # 始终保留起点
                                    for j in range(1, len(path) - 1, simplify_factor):
                                        simplified_path.append(path[j])
                                    simplified_path.append(path[-1])  # 始终保留终点
                                    path = np.array(simplified_path)
                                
                                self.planned_paths[i] = path
                                self.path_indices[i] = 0  # 重置路径索引
                                # print(f"无人机 {i} 规划路径成功，路径点数量: {len(path)}")
                            else:
                                # 路径无效或空路径，使用传统方法
                                self._move_with_traditional_method(i, time_step)
                                continue
                        else:
                            # 路径无效或空路径，使用传统方法
                            self._move_with_traditional_method(i, time_step)
                            continue
                    except Exception as e:
                        print(f"路径规划失败: {e}")
                        # 如果规划失败，使用旧方法或保持现有路径
                        if i not in self.planned_paths:
                            # 返回到传统方法
                            self._move_with_traditional_method(i, time_step)
                            continue
                else:
                    # 更新重规划计数器
                    self.replanning_counters[i] += 1
                
                # 如果有规划好的路径，沿着路径移动
                if i in self.planned_paths and self.planned_paths[i] is not None and len(self.planned_paths[i]) > 1:
                    path = self.planned_paths[i]
                    idx = self.path_indices.get(i, 0)
                    
                    if 0 <= idx < len(path) - 1:
                        # 获取下一个路径点
                        next_waypoint = path[idx]
                        
                        # 计算到下一个路径点的向量
                        to_waypoint = next_waypoint - self.client_positions[:, i]
                        dist_to_waypoint = np.linalg.norm(to_waypoint)
                        
                        # 如果已经很接近当前路径点，前进到下一个点
                        if dist_to_waypoint < 5.0:  # 设置一个较小的阈值
                            self.path_indices[i] = idx + 1
                            # 如果到达了最后一个点（目标）
                            if self.path_indices[i] >= len(path) - 1:
                                # 精确到达目标并标记为已到达
                                self.client_positions[:, i] = self.current_destinations[:, i]
                                self.reached_destination[i] = True
                                # 清除规划路径
                                del self.planned_paths[i]
                                del self.path_indices[i]
                                continue
                        
                        # 计算可以移动的距离
                        step_distance = self.velocities[i] * time_step
                        
                        # 初始化新位置为当前位置
                        new_pos = self.client_positions[:, i].copy()
                        
                        # 初始化已移动距离
                        moved_distance = 0
                        
                        # 沿路径移动到尽可能远的位置，但不超过允许的步长
                        new_idx = idx
                        while new_idx < len(path) - 1 and moved_distance < step_distance:
                            current_point = path[new_idx]
                            next_point = path[new_idx + 1]
                            
                            # 计算当前段向量
                            segment_vector = next_point - current_point
                            segment_length = np.linalg.norm(segment_vector)
                            
                            # 如果添加这个段会超过步长
                            if moved_distance + segment_length > step_distance:
                                # 移动部分距离
                                remaining = step_distance - moved_distance
                                if segment_length > 0:
                                    normalized = segment_vector / segment_length
                                    new_pos = new_pos + normalized * remaining
                                break
                            else:
                                # 完全移动到下一个点
                                new_pos = next_point.copy()
                                moved_distance += segment_length
                                new_idx += 1
                        
                        # 更新位置和索引
                        self.client_positions[:, i] = new_pos
                        self.path_indices[i] = new_idx
                        
                        # 如果到达最后一个路径点（目标）
                        if self.path_indices[i] >= len(path) - 1:
                            # 检查是否非常接近目标
                            if np.linalg.norm(self.client_positions[:, i] - self.current_destinations[:, i]) < 5.0:
                                self.client_positions[:, i] = self.current_destinations[:, i]  # 精确到达目标
                                self.reached_destination[i] = True
                            # 清除规划路径
                            del self.planned_paths[i]
                            del self.path_indices[i]
                    else:
                        # 索引无效，清除路径
                        if i in self.planned_paths:
                            del self.planned_paths[i]
                        if i in self.path_indices:
                            del self.path_indices[i]
                        # 使用传统方法
                        self._move_with_traditional_method(i, time_step)
                else:
                    # 没有有效路径，使用传统方法
                    self._move_with_traditional_method(i, time_step)
            else:
                # 路径规划器不可用，使用传统方法
                self._move_with_traditional_method(i, time_step)
            
            # 保存历史路径点
            if len(self.path_history[i]) > self.history_length:
                self.path_history[i].pop(0)
            self.path_history[i].append(self.client_positions[:, i].copy())
        
        # 应用边界约束
        self.apply_boundary_constraints()
        # 更新区域内客户端映射
        self._update_zone_clients()
        
        # 返回上一步位置
        return last_positions
    
    def move_clients(self, time_step=1):
        """
        在一个时间步长内移动所有客户端并更新时间步计数器
        
        参数:
            time_step: 时间步长，默认为1
            
        返回:
            上一步位置矩阵
        """
        # 调用不更新时间步的移动函数
        last_positions = self.move_clients_without_time_update(time_step)
        
        # 更新时间步计数器
        self.current_time_step += time_step
        
        # 返回上一步位置
        return last_positions
    
    def generate_valid_new_destination(self, client_idx):
        """
        为客户端生成新的目标位置，确保不在禁飞区内，且与当前位置有足够距离
        
        参数:
            client_idx: 客户端索引
            
        返回:
            新的目标位置坐标 (x, y)
        """
        # 如果设置了随机种子，基于客户端索引和轮次生成一个新的种子
        if self.seed is not None:
            # 使用原始种子、客户端ID和当前轮次生成新种子，确保可重复性但又有变化
            new_seed = self.seed + client_idx + self.round_counters[client_idx] * 1000
            np.random.seed(new_seed)
            
        current_pos = self.client_positions[:, client_idx]
        min_distance = max(self.width, self.height) * self.min_distance_factor * 0.66  # 适当减小最小距离
        
        # 随机选择一种飞行模式，增加变化性
        flight_mode = np.random.choice(['random', 'far', 'quadrant'], p=[0.6, 0.2, 0.2])
        
        if flight_mode == 'far':
            # 尽可能远的目标
            best_candidate = None
            max_distance = 0
            
            for _ in range(20):
                x = np.random.uniform(0, self.width)
                y = np.random.uniform(0, self.height)
                candidate = np.array([x, y])
                
                if self.is_in_no_fly_zone(candidate):
                    continue
                
                dist = np.linalg.norm(candidate - current_pos)
                if dist > max_distance and dist >= min_distance:
                    max_distance = dist
                    best_candidate = candidate
            
            if best_candidate is not None:
                return best_candidate
        
        elif flight_mode == 'quadrant':
            # 按象限生成，确保目标在不同的象限
            map_center_x = self.width / 2
            map_center_y = self.height / 2
            
            # 确定当前位置在哪个象限
            current_quadrant = 0
            if current_pos[0] >= map_center_x:
                if current_pos[1] >= map_center_y:
                    current_quadrant = 0  # 右上
                else:
                    current_quadrant = 1  # 右下
            else:
                if current_pos[1] >= map_center_y:
                    current_quadrant = 2  # 左上
                else:
                    current_quadrant = 3  # 左下
            
            # 随机选择一个不同的象限
            other_quadrants = [0, 1, 2, 3]
            other_quadrants.remove(current_quadrant)
            target_quadrant = np.random.choice(other_quadrants)
            
            # 设置目标象限的边界
            if target_quadrant == 0:  # 右上
                x_range = (map_center_x, self.width)
                y_range = (map_center_y, self.height)
            elif target_quadrant == 1:  # 右下
                x_range = (map_center_x, self.width)
                y_range = (0, map_center_y)
            elif target_quadrant == 2:  # 左上
                x_range = (0, map_center_x)
                y_range = (map_center_y, self.height)
            else:  # 左下
                x_range = (0, map_center_x)
                y_range = (0, map_center_y)
            
            # 在选定象限内尝试生成有效目标
            attempts = 0
            while attempts < 50:
                x = np.random.uniform(x_range[0], x_range[1])
                y = np.random.uniform(y_range[0], y_range[1])
                candidate = np.array([x, y])
                
                if self.is_in_no_fly_zone(candidate):
                    attempts += 1
                    continue
                
                dist_to_current = np.linalg.norm(candidate - current_pos)
                if dist_to_current >= min_distance:
                    return candidate
                
                attempts += 1
        
        # 默认随机生成模式或其他模式失败后的备选
        attempts = 0
        current_min_distance = min_distance
        while True:
            # 随机生成目的地坐标
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)
            new_destination = np.array([x, y])
            
            # 检查是否在禁飞区内
            if self.is_in_no_fly_zone(new_destination):
                continue
            
            # 检查与当前位置的距离
            dist_to_current = np.linalg.norm(new_destination - current_pos)
            
            if dist_to_current >= current_min_distance:
                return new_destination
            
            # 如果尝试次数过多，适当降低距离要求
            attempts += 1
            if attempts > 50:
                current_min_distance *= 0.9  # 降低距离要求
                attempts = 0
                # 如果距离要求已经很低，接受当前位置
                if current_min_distance < max(self.width, self.height) * 0.2:
                    return new_destination

    def apply_boundary_constraints(self):
        """确保无人机不会飞出边界，并避免在边界附近震荡"""
        # 增大边界检测范围
        boundary_margin = 30  # 增加边界检测边距
        
        # 检测接近边界的无人机
        near_left = (self.client_positions[0] < boundary_margin) & (self.client_speeds[0] < 0)
        near_right = (self.client_positions[0] > self.width - boundary_margin) & (self.client_speeds[0] > 0)
        near_bottom = (self.client_positions[1] < boundary_margin) & (self.client_speeds[1] < 0)
        near_top = (self.client_positions[1] > self.height - boundary_margin) & (self.client_speeds[1] > 0)

        # 对接近边界的无人机进行更平滑的转向
        for i in range(self.num_clients):
            # 记录是否在边界附近以便应用特殊处理
            is_near_boundary = near_left[i] or near_right[i] or near_bottom[i] or near_top[i]
            
            if is_near_boundary:
                # 计算到目标的向量
                to_target = self.current_destinations[:, i] - self.client_positions[:, i]
                dist_to_target = np.linalg.norm(to_target)
                
                # 记录原始速度大小
                original_speed = np.linalg.norm(self.client_speeds[:, i])
                
                if dist_to_target > 0:
                    direction_to_target = to_target / dist_to_target
                    current_direction = self.client_speeds[:, i] / (original_speed + 1e-8)  # 避免除零
                    
                    # 计算目标方向与当前速度方向的点积，评估角度偏差
                    alignment = np.dot(current_direction, direction_to_target)
                    
                    # 创建新的方向向量，尝试向目标方向转向，但做一些调整以避开边界
                    new_direction = np.zeros(2)
                    
                    # 根据接近的边界调整方向
                    if near_left[i]:
                        # 如果接近左边界，确保x方向分量为正，向右转
                        new_direction[0] = abs(direction_to_target[0]) + 0.3
                        new_direction[1] = direction_to_target[1]
                    elif near_right[i]:
                        # 如果接近右边界，确保x方向分量为负，向左转
                        new_direction[0] = -abs(direction_to_target[0]) - 0.3
                        new_direction[1] = direction_to_target[1]
                    elif near_bottom[i]:
                        # 如果接近下边界，确保y方向分量为正，向上转
                        new_direction[0] = direction_to_target[0]
                        new_direction[1] = abs(direction_to_target[1]) + 0.3
                    elif near_top[i]:
                        # 如果接近上边界，确保y方向分量为负，向下转
                        new_direction[0] = direction_to_target[0]
                        new_direction[1] = -abs(direction_to_target[1]) - 0.3
                    
                    # 归一化新方向
                    norm = np.linalg.norm(new_direction)
                    if norm > 0:
                        new_direction = new_direction / norm
                    else:
                        # 安全检查，避免零向量
                        new_direction = np.array([1.0, 0.0])  # 默认向右
                    
                    # 平滑转向：新方向是当前方向和目标方向的加权平均
                    # 避免剧烈转向，减少震荡
                    
                    # 根据距离边界的远近调整权重
                    # 越接近边界，新方向权重越大
                    boundary_factors = []
                    if near_left[i]:
                        boundary_factors.append(1.0 - self.client_positions[0, i] / boundary_margin)
                    if near_right[i]:
                        boundary_factors.append(1.0 - (self.width - self.client_positions[0, i]) / boundary_margin)
                    if near_bottom[i]:
                        boundary_factors.append(1.0 - self.client_positions[1, i] / boundary_margin)
                    if near_top[i]:
                        boundary_factors.append(1.0 - (self.height - self.client_positions[1, i]) / boundary_margin)
                    
                    boundary_weight = max(boundary_factors) if boundary_factors else 0.5
                    # 限制权重范围在0.3到0.9之间
                    boundary_weight = max(0.3, min(0.9, boundary_weight))
                    
                    # 计算当前方向与新方向的混合
                    # 如果正向目标，并且不会导致飞出边界，可以保持较多的当前方向
                    if alignment > 0.3:  # 如果当前方向大致朝向目标
                        # 减少转向强度，保持更多当前方向
                        boundary_weight *= 0.7
                    
                    # 最终方向混合
                    final_direction = (1.0 - boundary_weight) * current_direction + boundary_weight * new_direction
                    final_direction = final_direction / np.linalg.norm(final_direction)
                    
                    # 更新速度向量，保持原速度大小
                    self.client_speeds[:, i] = final_direction * original_speed

        # 强制约束：确保无人机不会飞出边界
        # 左边界
        hit_left = self.client_positions[0] < 0
        self.client_positions[0, hit_left] = 0
        self.client_speeds[0, hit_left] = abs(self.client_speeds[0, hit_left])  # 确保x速度方向向右

        # 右边界
        hit_right = self.client_positions[0] > self.width
        self.client_positions[0, hit_right] = self.width
        self.client_speeds[0, hit_right] = -abs(self.client_speeds[0, hit_right])  # 确保x速度方向向左

        # 下边界
        hit_bottom = self.client_positions[1] < 0
        self.client_positions[1, hit_bottom] = 0
        self.client_speeds[1, hit_bottom] = abs(self.client_speeds[1, hit_bottom])  # 确保y速度方向向上

        # 上边界
        hit_top = self.client_positions[1] > self.height
        self.client_positions[1, hit_top] = self.height
        self.client_speeds[1, hit_top] = -abs(self.client_speeds[1, hit_top])  # 确保y速度方向向下

    def visualize_predicted_paths(self, client_indices=None, ax=None):
        """可视化预测路径
        
        参数:
            client_indices: 要显示的客户端索引列表，如果为None则显示所有客户端
            ax: matplotlib轴对象，如果为None则创建新的
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.set_xlim(0, self.width)
            ax.set_ylim(0, self.height)
            
        # 如果未指定客户端索引，则显示所有客户端
        if client_indices is None:
            client_indices = range(self.num_clients)
        
        # 绘制禁飞区
        for zone in self.background.no_fly_zones:
            if zone['type'] == 'rectangle':
                rect = plt.Rectangle((zone['x'], zone['y']), zone['width'], zone['height'],
                                 fill=True, alpha=0.3, color='red')
                ax.add_patch(rect)
        
        # 绘制RSU
        for edge in self.background.edges:
            # RSU点
            ax.plot(edge.x, edge.y, 'bo', markersize=8)
            # RSU编号
            ax.text(edge.x + 5, edge.y + 5, f"Edge {edge.id}")
            # RSU通信范围
            circle = Circle((edge.x, edge.y), edge.range,
                            fill=False, linestyle='--', color='blue', alpha=0.5)
            ax.add_patch(circle)
        
        # 绘制客户端当前位置和目标位置
        colors = plt.cm.tab10(np.linspace(0, 1, len(client_indices)))
        
        for idx, i in enumerate(client_indices):
            # 当前位置
            ax.plot(self.client_positions[0, i], self.client_positions[1, i], 'o', color=colors[idx], markersize=8)
            ax.text(self.client_positions[0, i] + 5, self.client_positions[1, i] + 5, f"Client {i}")
            
            # 目标位置
            ax.plot(self.end_positions[0, i], self.end_positions[1, i], '*', color=colors[idx], markersize=10)
            
            # 绘制预测路径
            if self.predicted_paths[i]:
                path = np.array(self.predicted_paths[i])
                ax.plot(path[:, 0], path[:, 1], '--', color=colors[idx], alpha=0.7, linewidth=1.5)
        
        ax.set_title('客户端预测路径可视化')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.grid(True)
        
        return ax

    def get_average_rsu_stay_duration(self, rsu_idx=None):
        """
        获取客户端在RSU覆盖范围内的平均滞留时间
        
        参数:
            rsu_idx: RSU索引，如果为None则返回所有RSU的平均值
            
        返回:
            平均滞留时间（时间步）
        """
        if rsu_idx is not None:
            # 计算特定RSU的平均滞留时间
            total_duration = 0
            visit_count = self.rsu_visit_counts[rsu_idx]
            
            # 累加所有客户端在该RSU的滞留时间
            for client_idx in range(self.num_clients):
                # 累加已经结束的访问
                if rsu_idx in self.rsu_stay_durations[client_idx]:
                    total_duration += self.rsu_stay_durations[client_idx][rsu_idx]
                
                # 累加当前仍在进行的访问
                if rsu_idx in self.rsu_entry_times[client_idx]:
                    entry_time = self.rsu_entry_times[client_idx][rsu_idx]
                    current_duration = self.current_time_step - entry_time
                    total_duration += current_duration
            
            # 避免除以零
            if visit_count > 0:
                return total_duration / visit_count
            else:
                return 0
        else:
            # 计算所有RSU的平均滞留时间
            total_duration = 0
            total_visits = 0
            
            for rsu_idx in range(self.num_bs):
                # 使用递归调用获取每个RSU的平均滞留时间
                avg_duration = self.get_average_rsu_stay_duration(rsu_idx)
                total_duration += avg_duration * self.rsu_visit_counts[rsu_idx]
                total_visits += self.rsu_visit_counts[rsu_idx]
            
            # 避免除以零
            if total_visits > 0:
                return total_duration / total_visits
            else:
                return 0
                
    def get_rsu_stay_stats(self):
        """
        获取RSU滞留时间的详细统计信息
        
        返回:
            包含每个RSU滞留时间统计的字典
        """
        stats = {}
        for rsu_idx in range(self.num_bs):
            stats[rsu_idx] = {
                'avg_duration': self.get_average_rsu_stay_duration(rsu_idx),
                'visit_count': self.rsu_visit_counts[rsu_idx],
                'current_clients': len(self.zone_client_id[rsu_idx]),
                'max_clients': max([len(clients) for t, clients in enumerate(self.zone_client_id.values())]) if self.zone_client_id else 0
            }
        
        # 添加全局平均统计
        stats['global'] = {
            'avg_duration': self.get_average_rsu_stay_duration(),
            'total_visits': sum(self.rsu_visit_counts.values()),
            'current_coverage_ratio': sum(1 for c in range(self.num_clients) if any(c in clients for clients in self.zone_client_id.values())) / self.num_clients
        }
        
        return stats

    def predict_client_path(self, client_id, horizon):
        """
        使用轨迹预测器预测单个客户端在未来一段时间内的路径。

        参数:
            client_id: 要预测路径的客户端ID。
            horizon: 预测的时间范围（多少个时间步）。

        返回:
            numpy.ndarray: 预测的路径点数组，每个点是 (x, y) 坐标。如果无法预测，则返回空数组。
        """
        if self.trajectory_predictor is None:
            # print(f"警告: 轨迹预测器未初始化，无法预测客户端 {client_id} 的路径。")
            return np.array([])

        if not (0 <= client_id < self.num_clients):
            print(f"警告: 客户端ID {client_id} 无效。")
            return np.array([])

        # 准备预测器需要的输入数据
        # position_history: list of numpy arrays, each [2, num_clients], for self.history_length steps
        # current_destinations: numpy array [2, num_clients]
        # no_fly_zones: list of dicts, from self.background.no_fly_zones

        predictor_position_history = []
        # 检查所有客户端的历史数据长度
        min_len_across_clients = self.history_length
        for c_idx in range(self.num_clients):
            if len(self.path_history[c_idx]) < self.history_length:
                min_len_across_clients = min(min_len_across_clients, len(self.path_history[c_idx]))
        
        if min_len_across_clients < 1 : # 如果任何一个客户端连1条历史记录都没有，无法预测
            # print(f"警告: 存在客户端历史路径数据不足 (<1)，无法进行预测。")
            return np.array([])

        # 构造 predictor_position_history
        # 需要 self.history_length 步的数据，每一步是一个 [2, num_clients] 的np array
        for step_offset in range(self.history_length):
            current_step_positions = np.zeros((2, self.num_clients))
            for c_idx in range(self.num_clients):
                client_hist = self.path_history[c_idx]
                # 如果历史数据不足 self.history_length，则从头开始取，或者用最新的数据填充旧的数据点
                # 为了简单起见，如果不足，就用该客户端最新的有效位置填充较早的步骤
                idx_to_take = max(0, len(client_hist) - self.history_length + step_offset)
                if len(client_hist) > 0:
                    pos_data = client_hist[min(idx_to_take, len(client_hist) - 1)]
                    current_step_positions[:, c_idx] = pos_data
                else:
                    # 如果某个客户端完全没有历史，则使用其当前位置（或起点）
                    current_step_positions[:, c_idx] = self.client_positions[:, c_idx]
            predictor_position_history.append(current_step_positions)
        
        current_destinations_for_predictor = self.current_destinations # [2, num_clients]
        no_fly_zones_for_predictor = self.background.no_fly_zones

        try:
            predicted_full_trajectory_points = self.trajectory_predictor.predict_trajectory(
                uav_idx=client_id,
                position_history=predictor_position_history,
                current_destinations=current_destinations_for_predictor,
                no_fly_zones=no_fly_zones_for_predictor
            )

            if predicted_full_trajectory_points is not None and predicted_full_trajectory_points.ndim == 2 and predicted_full_trajectory_points.shape[1] == 2:
                # predicted_full_trajectory_points 是一个 numpy 数组 [max_horizon, 2]
                # 根据请求的 horizon 截取
                return predicted_full_trajectory_points[:horizon]
            else:
                # print(f"客户端 {client_id} 预测返回的轨迹格式不正确或为空。")
                return np.array([])
        except Exception as e:
            print(f"客户端 {client_id} 路径预测时发生错误: {e}")
            import traceback
            traceback.print_exc() # 打印详细的错误堆栈
            return np.array([])