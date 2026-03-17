import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
import copy
import random
import gc  # 添加垃圾回收模块
from tqdm import tqdm
# 丢包处理相关导入已删除

class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, torch.tensor(label)  # 确保 label 是 torch.Tensor 类型

class Client():
    def __init__(self,dataset=None,id=None,idx=None,device=None,ep=None,init_model=None,learning_rate=0.001):
        self.dataset = dataset  # 保存原始数据集引用
        self.idx = idx  # 保存数据索引
        # 只有当idx不为空时才创建DataLoader
        if idx and len(idx) > 0:
            self.ldr_train = DataLoader(DatasetSplit(dataset, idx), batch_size=64, shuffle=True, drop_last=True)
        else:
            self.ldr_train = None
        self.id=id
        self.device=device
        self.ep=1  # 无人机的localepoch永远设置为1
        self.learning_rate=learning_rate  # 保存学习率参数
        self.model=copy.deepcopy(init_model)  # 使用深拷贝确保每个客户端有独立的模型实例
        self.loss_func = nn.CrossEntropyLoss()
        self.violencity=20*random.uniform(0.85,1.15)
        self.computer=2*self.ep
        self.communication=2.5*random.uniform(0.85,1.15)
        self.wide=1*random.uniform(0.85,1.15)
        self.datasetsize=len(self.ldr_train.dataset) if self.ldr_train else 0
    def local_update(self):
        if not self.ldr_train:
            return self.model.state_dict(), 0.0, []
        
        self.model.to(self.device)
        self.model.train()
        optimizer=optim.SGD(self.model.parameters(),lr=self.learning_rate)
        epoch_loss=[]
        
        # 计算总的训练图片数量
        total_samples = len(self.ldr_train.dataset) if self.ldr_train else 0
        
        for iter in range(self.ep):
            batch_loss=[]
            # 为每个epoch添加进度条，显示batch进度和图片数量
            with tqdm(self.ldr_train, 
                     desc=f"客户端{self.id} Epoch {iter+1}/{self.ep}", 
                     unit="batch",
                     postfix={"总图片数": total_samples},
                     ncols=120) as pbar:
                for batch_idx,(image,label) in enumerate(pbar):
                    images,labels=image.to(self.device),label.to(self.device)
                    
                    # 跳过batch size小于2的batch，避免BatchNorm错误
                    if images.size(0) < 2:
                        continue
                        
                    self.model.zero_grad()
                    log_probs=self.model(images)
                    loss=self.loss_func(log_probs,labels)
                    loss.backward()
                    optimizer.step() # 修改条件
                    batch_loss.append(loss.item())
                    
                    # 更新进度条显示当前batch的损失
                    pbar.set_postfix({
                        "总图片数": total_samples,
                        "当前batch大小": len(images),
                        "损失": f"{loss.item():.4f}"
                    })
            if batch_loss:
                epoch_loss.append(sum(batch_loss)/len(batch_loss))
        
        avg_loss = sum(epoch_loss) / len(epoch_loss) if epoch_loss else 0.0
        
        # 获取梯度
        gradients = [param.grad.clone().detach() for param in self.model.parameters() if param.grad is not None]

        # 训练完成后清理内存
        del optimizer
        gc.collect()  # 强制垃圾回收
        
        return self.model.state_dict(), avg_loss, gradients
    def send_to_edge(self, edgeserver, updated_model_state):
        num_samples = len(self.ldr_train.dataset) if self.ldr_train else 0
        
        client_data = {
            'client_id': self.id,
            'num_samples': num_samples,
            'path_history': getattr(self, 'path_history', [])
        }
        edgeserver.receive_from_client(
            client_id=self.id,
            cshared_state_dict=updated_model_state,
            num_sample=num_samples,
            client_data=client_data
        )
        return None

    def receive_from_edge(self, eshared_state_dict, current_round=None):
        # 使用深拷贝以避免多客户端共享模型状态
        self.model.load_state_dict(copy.deepcopy(eshared_state_dict))
        
        # 记录接收到模型的轮次信息（如果需要）
        if current_round is not None:
            # print(f"客户端 {self.id} 在轮次 {current_round} 接收到模型")
            pass
        
        return None

class SimpleClient(Client):
    def __init__(self,dataset,id,idx,device,ep,init_model,learning_rate):
        super(SimpleClient,self).__init__(dataset,id,idx,device,ep,init_model,learning_rate)
        self.loss_func=nn.CrossEntropyLoss()
        self.ldr_train = DataLoader(DatasetSplit(dataset, idx), batch_size=256, shuffle=True)
        self.model=init_model

    def set_position(self, position):
        """设置客户端位置"""
        self.position = position
        
    def set_destination(self, destination):
        """设置客户端目标位置"""
        self.destination = destination
        
    def get_speed(self):
        """获取客户端移动速度"""
        return self.violencity