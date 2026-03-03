"""
==================================================
 Project/Script Name : transforms.py
 Author             : Shenni Liang
 Created On         : 2026-03-02
 Last Modified By   : Shenni Liang
 Last Modified On   : 2025-03-02
 Version            : 1.0
 Description        : Inference Pipeline for Backbones
==================================================
"""

import torch
import torchvision.transforms.v2 as T

class EmbryoVideoTransforms:
    def __init__(self, image_size = 224, train = True):
        self.train = train
        self.image_size = image_size
    
    def __call__(self, clip):
        # Convert list to images to a 4D Tensor: [T, C, H, W]
        clip = torch.stack([T.functional.to_image(f) for f in clip])
        clip = T.functional.to_dtype(clip, torch.float32, scale = True)

        if self.train: 
            # Use 'v2' transforms which handle [T, C, H, W] automatically
            # and apply the SAME random parameters to all T frames.
            augmentor = T.Compose([
                T.RandomResizedCrop(size=(self.image_size, self.image_size), antialias=True),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            return augmentor(clip)
        else:
            # Validation/Inference: Simple Resize and Center Crop
            eval_transform = T.Compose([
                T.Resize(self.image_size, antialias = True),
                T.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
            ])
            return eval_transform(clip)
        
