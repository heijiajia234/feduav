import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
import random
import numpy as np
from edge import Edge

class Background:
    def __init__(self, width=800, height=800, seed=None, selection_algorithm='random', init_model=None):
        """
        初始化模拟区域
        
        参数:
            width: 区域宽度，默认800
            height: 区域高度，默认800
            seed: 随机种子，用于控制随机生成的内容
            selection_algorithm: 选择算法类型
            init_model: 初始模型
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self.width = width
        self.height = height
        self.area = np.zeros((height, width))
        self.selection_algorithm = selection_algorithm
        self.init_model = init_model
        
        # 初始化禁飞区和边缘服务器
        self.edges, self.no_fly_zones = self.initial()
        
        # 生成10个等分区域
        self.regions = self.generate_regions()
    
    def generate_no_fly_zones(self):
        """生成三个禁飞区，全部为正方形，位置分散且尺寸小"""
        no_fly_zones = []
        
        # 第一个禁飞区：正方形（左上区域）
        x1 = 100
        y1 = 200
        size1 = 110
        no_fly_zones.append({
            'type': 'rectangle',
            'x': x1,
            'y': y1,
            'width': size1,
            'height': size1
        })
        
        # 第二个禁飞区：正方形（右上区域）
        x2 = self.width - 170
        y2 = 100
        size2 = 110
        no_fly_zones.append({
            'type': 'rectangle',
            'x': x2,
            'y': y2,
            'width': size2,
            'height': size2
        })
        
        # 第三个禁飞区：正方形（下方区域）
        x3 = self.width / 2 - 35
        y3 = self.height - 170
        size3 = 110
        no_fly_zones.append({
            'type': 'rectangle',
            'x': x3,
            'y': y3,
            'width': size3,
            'height': size3
        })
        
        return no_fly_zones
    
    def generate_edges(self):
        """生成Edge实例（作为RSU），使用X形布局（5个RSU）"""
        edges = []
        
        # 设置RSU半径
        radius = 125
        
        # X形布局的5个RSU位置
        fixed_positions = [
            (200,200),
            (600,200),            # 右上
            (400,400),            # 中心
            (200,600),            # 左下
            (600,600)             # 右下
        ]

        for i, (x, y) in enumerate(fixed_positions):
            edge = Edge(id=i, selection_algorithm=self.selection_algorithm, init_model=self.init_model)
            edge.x = x
            edge.y = y
            edge.range = radius
            
            edges.append(edge)
        
        return edges
    def initial(self):
        """初始化方法，生成禁飞区和边缘服务器"""
        # 生成禁飞区
        self.no_fly_zones = self.generate_no_fly_zones()
        # 生成边缘服务器
        self.edges = self.generate_edges()
        
        return self.edges, self.no_fly_zones
    
    def generate_regions(self):
        """生成10个等分区域"""
        regions = []
        
        # 5x2的网格布局，创建10个区域
        grid_x = 5
        grid_y = 2
        
        region_width = self.width / grid_x
        region_height = self.height / grid_y
        
        # 10种不同的颜色
        colors = [
            'lightblue', 'lightgreen', 'lightyellow', 'lightcoral', 'lightpink',
            'lightgray', 'lightsteelblue', 'lightseagreen', 'lightsalmon', 'lightcyan'
        ]
        
        region_id = 0
        for i in range(grid_y):
            for j in range(grid_x):
                x_start = int(j * region_width)
                x_end = int((j + 1) * region_width) if j < grid_x - 1 else self.width
                y_start = int(i * region_height)
                y_end = int((i + 1) * region_height) if i < grid_y - 1 else self.height
                
                regions.append({
                    'id': region_id,
                    'name': f'Region {region_id}',
                    'bounds': {
                        'x_min': x_start,
                        'x_max': x_end,
                        'y_min': y_start,
                        'y_max': y_end
                    },
                    'color': colors[region_id % len(colors)],
                    'alpha': 0.3
                })
                region_id += 1
        
        return regions

    def visualize(self, show_regions=True):
        """可视化模拟区域"""
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        
        # 绘制区域（如果启用）
        if show_regions and hasattr(self, 'regions'):
            for region in self.regions:
                bounds = region['bounds']
                width = bounds['x_max'] - bounds['x_min']
                height = bounds['y_max'] - bounds['y_min']
                
                # 绘制区域背景
                rect = Rectangle((bounds['x_min'], bounds['y_min']), width, height,
                                fill=True, alpha=region['alpha'], color=region['color'],
                                edgecolor='black', linewidth=1)
                ax.add_patch(rect)
                
                # 添加区域标签
                center_x = bounds['x_min'] + width / 2
                center_y = bounds['y_min'] + height / 2
                ax.text(center_x, center_y, region['name'], 
                       ha='center', va='center', fontsize=10, fontweight='bold')
        
        # 绘制禁飞区
        for zone in self.no_fly_zones:
            if zone['type'] == 'rectangle':
                rect = Rectangle((zone['x'], zone['y']), zone['width'], zone['height'],
                                 fill=True, alpha=0.7, color='red', edgecolor='darkred', linewidth=2)
                ax.add_patch(rect)
        
        # 绘制Edge (RSU)
        for edge in self.edges:
            # Edge点
            ax.plot(edge.x, edge.y, 'bo', markersize=10)
            # Edge编号
            ax.text(edge.x + 10, edge.y + 10, f"Edge {edge.id}", fontweight='bold')
            # Edge通信范围
            circle = Circle((edge.x, edge.y), edge.range,
                            fill=False, linestyle='--', color='blue', alpha=0.6, linewidth=2)
            ax.add_patch(circle)
        
        title = f'模拟区域 ({self.width}x{self.height})'
        if show_regions:
            title += ' - 10个等分区域'
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        plt.show()


# 演示代码
if __name__ == "__main__":
    bg = Background(seed=42)  # 设置随机种子以便复现
    bg.visualize()
    # 测试坐标信息查询
    test_point = (250, 250)