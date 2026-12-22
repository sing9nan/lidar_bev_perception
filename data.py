from torch.utils.data import Dataset
import numpy as np
import torch


class BEVDataset(Dataset):
    def __init__(self, path, overfit, do_augment=False):
        archive = np.load(path, allow_pickle=False)
        self.do_augment = do_augment
        self.bev = archive["bev"] if not overfit else archive["bev"][:10] 
        self.heatmap = archive["heatmap"] if not overfit else archive["heatmap"][:10] 
        self.inds = archive["inds"] if not overfit else archive["inds"][:10] 
        self.mask = archive["mask"] if not overfit else archive["mask"][:10] 
        self.reg = archive["reg"] if not overfit else archive["reg"][:10] 
        self.height = archive["height"] if not overfit else archive["height"][:10] 
        self.dims = archive["dims"] if not overfit else archive["dims"][:10] 
        self.rot = archive["rot"] if not overfit else archive["rot"][:10] 
        self.boxes = archive["boxes"] if not overfit else archive["boxes"][:10] 
        self.box_mask = archive["box_mask"] if not overfit else archive["box_mask"][:10] 

    def __len__(self):
        return len(self.bev)

    def __getitem__(self, index):
        bev = torch.from_numpy(self.bev[index].astype(np.float32) / 255.0)  
        target = {
            "heatmap": torch.from_numpy(self.heatmap[index].astype(np.float32) / 255.0),
            "inds": torch.from_numpy(self.inds[index].astype(np.int64)),
            "mask": torch.from_numpy(self.mask[index].astype(np.bool)),
            "reg": torch.from_numpy(self.reg[index].astype(np.float32)),
            "height": torch.from_numpy(self.height[index].astype(np.float32)),
            "dims": torch.from_numpy(self.dims[index].astype(np.float32)),
            "rot": torch.from_numpy(self.rot[index].astype(np.float32)),
        }
        boxes = torch.from_numpy(self.boxes[index].astype(np.float32))
        mask = torch.from_numpy(self.box_mask[index].astype(bool)) 
        if self.do_augment and torch.rand(1).item() < 0.5:
            bev = torch.flip(bev, dims=[-2])
            target["heatmap"] = torch.flip(target["heatmap"], dims=[-2])
            target["inds"] = (99 - target["inds"] // 88) *88 + (target["inds"] % 88) 
            target["reg"][:,1] = -target["reg"][:,1]
            target["rot"][:, 0] = 1 - target["rot"][:, 0] 
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]

        return (
           bev,
           target,
           boxes,
           mask,
        )
