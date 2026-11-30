import torch
from torch import nn

class DeepMLP(nn.Module):
    def __init__(self, n_features=8, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features,128),nn.ReLU(),nn.BatchNorm1d(128),nn.Dropout(.20),
          nn.Linear(128,64),nn.ReLU(),nn.BatchNorm1d(64),nn.Dropout(.20),
          nn.Linear(64,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,n_classes))
    def forward(self, x): return self.net(x)

class AttNet(nn.Module):
    def __init__(self, n_features=8, n_classes=5):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(n_features,32),nn.ReLU(),nn.BatchNorm1d(32),nn.Dropout(.20),nn.Linear(32,n_features))
        self.backbone = nn.Sequential(nn.Linear(n_features,64),nn.ReLU(),nn.BatchNorm1d(64),nn.Dropout(.20),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,n_classes))
    def forward(self,x): return self.backbone(x * torch.softmax(self.attention(x),dim=1))
    def attention_weights(self,x): return torch.softmax(self.attention(x),dim=1)
