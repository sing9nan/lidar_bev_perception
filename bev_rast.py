import torch
import numpy as np
VALID_X = (0, 69.12)
VALID_Y = (-39.68, 39.68)
VALID_Z = (-3, 1)

CELL_SIZE = 0.16 # m
BEV_WIDTH = 496 # range / cell_size
BEV_HEIGHT = 432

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