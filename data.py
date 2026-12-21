from torch.utils.data import Dataset
import numpy as np
import torch


class BEVDataset(Dataset):
    def __init__(self, path):
        archive = np.load(path, allow_pickle=False)

        self.bev = archive["bev"]
        self.heatmap = archive["heatmap"]
        self.inds = archive["inds"]
        self.mask = archive["mask"]
        self.reg = archive["reg"]
        self.height = archive["height"]
        self.dims = archive["dims"]
        self.rot = archive["rot"]
        self.boxes = archive["boxes"]
        self.box_mask = archive["box_mask"]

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
