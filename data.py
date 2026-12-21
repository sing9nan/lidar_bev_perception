from torch.utils.data import Dataset
import numpy as np
import torch


class BEVDataset(Dataset):
    def __init__(self, path):
        archive = np.load(path, allow_pickle=False)

        self.bev = archive["bev"][:10]
        self.heatmap = archive["heatmap"][:10]
        self.inds = archive["inds"][:10]
        self.mask = archive["mask"][:10]
        self.reg = archive["reg"][:10]
        self.height = archive["height"][:10]
        self.dims = archive["dims"][:10]
        self.rot = archive["rot"][:10]
        self.boxes = archive["boxes"][:10]
        self.box_mask = archive["box_mask"][:10]

    def __len__(self):
        return len(self.bev)

    def __getitem__(self, index):
        target = {
            "heatmap": torch.from_numpy(self.heatmap[index].astype(np.float32) / 255.0),
            "inds": torch.from_numpy(self.inds[index].astype(np.int64)),
            "mask": torch.from_numpy(self.mask[index].astype(np.bool)),
            "reg": torch.from_numpy(self.reg[index].astype(np.float32)),
            "height": torch.from_numpy(self.height[index].astype(np.float32)),
            "dims": torch.from_numpy(self.dims[index].astype(np.float32)),
            "rot": torch.from_numpy(self.rot[index].astype(np.float32)),
        }
        return (
            torch.from_numpy(self.bev[index].astype(np.float32) / 255.0),
            target,
            torch.from_numpy(self.boxes[index].astype(np.float32)),
            torch.from_numpy(self.box_mask[index].astype(bool)),
        )
