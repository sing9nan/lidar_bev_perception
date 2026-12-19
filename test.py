from bev_rast import bev_convert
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
cv2.imshow("Image Window", p1[1,:,:])
print(p1.shape)
cv2.waitKey(0)

print(p.shape, b.shape)