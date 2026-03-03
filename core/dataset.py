"""
==================================================
 Project/Script Name : dataset.py
 Author             : Shenni Liang
 Created On         : 2026-03-02
 Last Modified By   : Shenni Liang
 Last Modified On   : 2025-03-02
 Version            : 1.0
 Description        : Inference Pipeline for Backbones
==================================================
"""

import torch
from torch.utils.data import Dataset
import cv2
import pandas as pd
import numpy as np
import os
import warnings
from pathlib import Path
import torchvision

class EmbryoDataset(Dataset):
    def __init__(self, csv_file, num_frames = 16, transform = None):
        """
        Initialize the EmbryoDataset.
        Args:
            csv_file (str): Path to the CSV file containing metadata.
            root_dir (str): Root directory of the dataset.
            num_frames (int): Number of frames to sample from each video.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data = pd.read_csv(csv_file, header = None, delimiter = ",")
        self.num_frames = num_frames
        self.transform = transform

    def __len__(self):
        return len(self.data)
    
    def _sample_indices(self, total_frames):
        if total_frames < self.num_frames:
            # If video has fewer frames than num_frames, repeat frames
            indices = list(range(total_frames)) + [total_frames - 1] * (self.num_frames - total_frames)
            return np.array(indices)
        else:
            # Uniformly sample num_frames from the video
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        return indices
    
    def __getitem__(self, idx):
        video_path = self.data.iloc[idx][0]
        label = self.data.iloc[idx][1]

        frames = self.__load_video(video_path) # [T, C, H, W]

        indices = self._sample_indices(len(frames))
        clip = [frames[i] for i in indices] # [num_frames, C, H, W]

        if self.transform:
            clip = self.transform(clip)

        return clip, torch.tensor(label)

    def __load_video(self, video_path):
        if not os.path.isdir(video_path):
            warnings.warn(f"Sample path is not a directory: {video_path}")

        img_files = sorted(Path(video_path).glob("*.jpg"), key=lambda x: int(x.stem.split("_")[1]))  # Assuming frame files are named as "frame_0.jpg", "frame_1.jpg", etc.

        if len(img_files) == 0:
            warnings.warn(f"No image files found in directory: {video_path}")
            return
        
        clip = []
        for f in img_files:
            try:
                img = torchvision.io.decode_image(f, mode = torchvision.io.ImageReadMode.RGB) # [C, H, W]
                clip.append(img)
            except Exception as e:
                warnings.warn(f"Error loading image {f}: {e}")
                return
        clip = torch.stack(clip, dim = 0) # [T, C, H, W]

        return clip
        

    