"""
Fast offline-compatible CIFAR-10 and CIFAR-100 PyTorch Dataset wrapper backed by
HuggingFace datasets (`uoft-cs/cifar10`, `uoft-cs/cifar100`) cached in HF_HOME.
"""

import torch
from torch.utils.data import Dataset
from datasets import load_dataset


class HFCifarDataset(Dataset):
    def __init__(self, name="cifar10", split="train", transform=None):
        hf_name = "uoft-cs/cifar10" if name == "cifar10" else "uoft-cs/cifar100"
        self.ds = load_dataset(hf_name, split=split)
        self.img_key = "img"
        self.label_key = "label" if name == "cifar10" else "fine_label"
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item[self.img_key]
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(item[self.label_key])
