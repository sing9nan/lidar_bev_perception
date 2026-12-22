import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
VALID_X = (0, 69.12)
VALID_Y = (-39.68, 39.68)
VALID_Z = (-3, 1)

CELL_SIZE = 0.16 # m
BEV_WIDTH = 496 # range / cell_size
BEV_HEIGHT = 432

X_MIN, X_MAX = 0.0, 70.4
Y_MIN, Y_MAX = -40.0, 40.0
Z_MIN, Z_MAX = -3.0, 1.0
RESOLUTION = 0.2
OUTPUT_STRIDE = 4
GRID_H = int(round((Y_MAX - Y_MIN) / RESOLUTION))
GRID_W = int(round((X_MAX - X_MIN) / RESOLUTION))
OUT_H, OUT_W = GRID_H // OUTPUT_STRIDE, GRID_W // OUTPUT_STRIDE
OUTPUT_RESOLUTION = RESOLUTION * OUTPUT_STRIDE

def bev_convert(point:torch.Tensor):
    # point (N,4)
    valid_mask = ((point[:,0] >= VALID_X[0]) & (point[:,0] < VALID_X[1]) & 
                (point[:,1] >= VALID_Y[0]) & (point[:,1] < VALID_Y[1]) &
                (point[:,2] >= VALID_Z[0]) & (point[:,2] < VALID_Z[1]))
    valid_pt = point[valid_mask]

    flat_idx = ((valid_pt[:,1]-VALID_Y[0]) // CELL_SIZE + BEV_WIDTH * ((valid_pt[:,0]-VALID_X[0]) // CELL_SIZE)).to(torch.int64)
    num_pt = torch.bincount(flat_idx,minlength=BEV_WIDTH*BEV_HEIGHT).reshape((BEV_HEIGHT,BEV_WIDTH)) 
    
    intensity_map = torch.bincount(flat_idx,minlength=BEV_WIDTH*BEV_HEIGHT,weights=valid_pt[:,3]).reshape((BEV_HEIGHT,BEV_WIDTH))  
    mean_intensity = intensity_map/ num_pt.clamp(min=1)

    max_z = torch.full((BEV_HEIGHT*BEV_WIDTH, ), VALID_Z[0], dtype=valid_pt.dtype)
    max_z.scatter_reduce_(0, flat_idx, valid_pt[:, 2], reduce="amax", include_self=False)
    max_z = max_z.reshape(BEV_HEIGHT, BEV_WIDTH)
    max_z = (max_z - VALID_Z[0]) / (VALID_Z[1] - VALID_Z[0])


    log_density = torch.clamp(torch.log(1+num_pt) / np.log(32), max=1)
    bev_fmap = torch.stack((log_density, mean_intensity, max_z), dim=0)
    return bev_fmap

def get_bev_boxes(boxes:torch.Tensor):
    # N, (x, y, z, l, w, h, yaw)
    valid_mask = ((boxes[:,0] >= VALID_X[0]) & (boxes[:,0] < VALID_X[1]) & 
                (boxes[:,1] >= VALID_Y[0]) & (boxes[:,1] < VALID_Y[1]) &
                (boxes[:,2] >= VALID_Z[0]) & (boxes[:,2] < VALID_Z[1]))
    valid_boxes = boxes[valid_mask]
    u_center = (valid_boxes[:,1]-VALID_Y[0]) / CELL_SIZE
    v_center = (valid_boxes[:,0]-VALID_X[0]) / CELL_SIZE

    l = valid_boxes[:,3]/2 / CELL_SIZE
    w = valid_boxes[:,4]/2 / CELL_SIZE
    c = torch.cos(valid_boxes[:,6]) 
    s = torch.sin(valid_boxes[:,6])
    ll = torch.stack((u_center + w*c + l*s, 
                      v_center + l*c - w*s),dim=0).T

    lr = torch.stack((u_center - w*c + l*s,
                      v_center + l*c + w*s),dim=0).T
    
    bl = torch.stack((u_center + w*c - l*s, 
                      v_center - l*c - w*s),dim=0).T
    
    br = torch.stack((u_center - w*c - l*s, 
                      v_center - l*c + w*s),dim=0).T

    mat = torch.stack((ll,lr,br,bl),dim=-1).transpose(1,2)
    return mat 

def nms_peaks(heatmap:torch.Tensor):
    filtered = torch.max_pool2d(heatmap,3,stride=1,padding=1)
    mask = filtered == heatmap
    peaks = filtered * mask
    return peaks 

def top_k_centers(heatmap:torch.Tensor, k:int):
    B, C, H, W = heatmap.shape
    filtered_hm = nms_peaks(heatmap)
    flat_hm = filtered_hm.flatten(-2,-1)  
    k = min(k, H*W)
    classes_scores, class_indices = torch.topk(flat_hm, k) # topk per classes

    # flat = row*W + col
    row = (class_indices // W).float()
    col = (class_indices % W).float()
    scores, ranks = torch.topk(classes_scores.flatten(-2,-1),k) # topk over the C*k, ranks: flat_index of the topk per classes tensor
    class_id = (ranks // k).int()

    flat_idx = torch.gather(class_indices.flatten(-2,-1),1,ranks) # retrieve the flat_idx to the heatmap 
    row = torch.gather(row.flatten(-2,-1),1,ranks)
    col = torch.gather(col.flatten(-2,-1),1,ranks)

    return scores, flat_idx, class_id, row, col

def gather_map(features:torch.Tensor, idx:torch.Tensor):
    features = features.flatten(-2,-1).transpose(-2,-1)
    print(features.shape)
    return torch.gather(features, 1, idx[:,:,None].expand(-1,-1,features.shape[-1]))

def decode_prediction(predict: dict[str, torch.Tensor], score_threshold=0.05, k=100):
    heatmap = torch.sigmoid(predict["heatmap"])
    B = heatmap.shape[0]
    scores, flat_idx, class_ids, row, col = top_k_centers(heatmap,k)

    offset = gather_map(predict["reg"],flat_idx)
    z = gather_map(predict["height"],flat_idx)
    z = z.squeeze(dim=2)
    dimensions = gather_map(predict["dims"],flat_idx)
    rotation = gather_map(predict["rot"],flat_idx)

    x = (col + offset[:,:,0]) * OUTPUT_RESOLUTION + X_MIN
    y = (OUT_H - (row + offset[:,:,1])) * OUTPUT_RESOLUTION + Y_MIN

    length = torch.exp(dimensions[...,0])
    width = torch.exp(dimensions[...,1])
    height = torch.exp(dimensions[...,2]) 

    theta = torch.atan2(rotation[...,0],rotation[...,1])

    detected_boxes = []
    for b in range(B):
        box = torch.vstack((x[b,:], y[b,:], z[b,:], length[b,:], width[b,:], height[b,:], theta[b,:])).T.detach().cpu().numpy()
        score = scores[b,:].detach().cpu().numpy()
        classid = class_ids[b,:].detach().cpu().numpy()

        keep = score > score_threshold
        detected_boxes.append(
            {"boxes": box[keep],
             "scores": score[keep],
             "classes": classid[keep]
             })
    return detected_boxes
    