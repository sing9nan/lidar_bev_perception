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

cv2.polylines(img, bx.astype(np.int32), isClosed=True, color=(0, 255, 255), thickness=1)

cv2.imshow("Image Window", img)

cv2.waitKey(0)