import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 1

class Residual2D(nn.Module):
    def __init__(self, in_dim:int, out_dim:int, stride:int ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim,out_dim,3,stride,padding=1,bias=False)
        self.norm1 = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_dim,out_dim,3,padding=1,bias=False)
        self.norm2 = nn.BatchNorm2d(out_dim)
        self.resid = (
        nn.Sequential(nn.Conv2d(in_dim, out_dim, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_dim))
        if stride != 1 or in_dim != out_dim else nn.Identity())
        

    def forward(self, x):
        h1 = self.relu(self.norm1(self.conv1(x)))
        h2 = self.norm2(self.conv2(h1))
        return self.relu(h2 + self.resid(x))

class Encoder(nn.Module):
    # Encode BEV map (B, C, 432, 496) -> feature map (B, 128, 108, 124)
    def __init__(self, in_dim:int=4):
       
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_dim, 64, 3, padding=1, bias=False), 
                                  nn.BatchNorm2d(64),
                                  nn.ReLU(),
                                  Residual2D(64,64,1),
                                  Residual2D(64,64,1))
        self.block1 = self.make_stage(64,128,3,2)
        self.block2 = self.make_stage(128,128,3,2)
        self.block3 = self.make_stage(128,256,3,2)
        self.combine = nn.Sequential(nn.Conv2d(512, 128, 3, padding=1, bias=False), 
                                    nn.BatchNorm2d(128),
                                    nn.ReLU(),)
    
    def make_stage(self, in_ch, out_ch, n, stride):
        layers = [Residual2D(in_ch, out_ch, stride)]
        layers += [Residual2D(out_ch, out_ch, 1) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        h1  = self.stem(x)
        s2 = self.block1(h1) 
        s4 = self.block2(s2) 
        s8 = self.block3(s4)

        out2 = F.interpolate(s2, size=(s4.shape[2], s4.shape[3]), mode='bilinear', align_corners=False) 
        out8 = F.interpolate(s8, size=(s4.shape[2], s4.shape[3]), mode='bilinear', align_corners=False)
        
        return self.combine(torch.concat((out2,s4,out8),dim=1))

class PredictionHead(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), 
                                    nn.BatchNorm2d(64),
                                    nn.ReLU(),
                                    nn.Conv2d(64, out_dim, 1), )

    def forward(self, x):
        return self.layers(x)

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(4)
        self.heads = nn.ModuleDict({
            "heatmap": PredictionHead(NUM_CLASSES), # BEV heatmap
            "reg": PredictionHead(2), # residual to x,y in 3D
            "height": PredictionHead(1), # z
            "dims": PredictionHead(3), # length, width, height of the object
            "rot": PredictionHead(2), # sin, cos
        })
        nn.init.constant_(self.heads["heatmap"].layers[-1].bias, -2.19) # initialize bias term in heatmap to produce near 0.1 probability to all cells

    def forward(self, x):
        feat = self.encoder(x)
        return {name: head(feat) for name, head in self.heads.items()}
