from bev_rast import bev_convert, get_bev_boxes
import torch

a = torch.tensor(((0.32,0.16,0,0),(-10,2,3,4)))
f = bev_convert(a)
print(f.shape)

import numpy as np
import cv2

data = np.load("data/debug_frames.npz", allow_pickle=True)
points = data["points"]
boxes = data["boxes"]
frame_ids = data["frame_ids"]

p = points[0]
b = boxes[0]
p = torch.tensor(p)
f1 = bev_convert(p)

p1 = f1.detach().numpy()
b = torch.tensor(b)
bx = get_bev_boxes(b)
bx = bx.numpy()


ch = p1[2,:,:]  

img = np.ascontiguousarray((ch * 255).clip(0, 255).astype(np.uint8))
img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)   

# cv2.polylines(img, bx.astype(np.int32), isClosed=True, color=(0, 255, 255), thickness=1)

# cv2.imshow("Image Window", img)

# cv2.waitKey(0)

from detector  import Residual2D
# device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
with torch.autocast(device_type="cuda", dtype=torch.float16,):
    # x = torch.randn(2, 64, 100, 88)
    # y = Residual2D(64, 64, 1)(x)
    # print(y.shape) 

    # y = Residual2D(64, 128, 2)(x)
    # print(y.shape)

    # # test 3: gradients
    # block = Residual2D(64, 128, 2)
    # block(x).sum().backward()
    # for name, p in block.named_parameters():
    #     assert p.grad is not None, name

    # from detector import Detector 
    # m =  Detector()
    # x = torch.randn(2, 4, 432, 496)
    # out = m(x)
    # sum(v.sum() for v in out.values()).backward()

    # for name, p in m.named_parameters():
    #     assert p.grad is not None, f"no grad: {name}"
    #     assert torch.isfinite(p.grad).all(), f"bad grad: {name}"
    # from loss_function import focal_loss, regression_loss
    # tar = torch.zeros((1,5,5))
    # tar[:,:,-1] = torch.ones((1,1,5))
    # pred = torch.ones((1,5,5)) * -100
    # l = focal_loss(tar,pred)

    # target = torch.flatten(tar,-2,-1)
    # target = torch.zeros((2,64,2))
    # target[0,25,0] = 10
    # predict = torch.zeros((2,2,5,5))
    # predict[:,:,4,0] = 2
    # idx = torch.ones((2,64))
    # idx[0,25] = 20
    # valid = torch.zeros((2,64), dtype=torch.bool)
    # valid[0,25] = 1
    # valid[1,25] = 1
    # regression_loss(target,predict,idx,valid)

    from workflow import train
    train(None)