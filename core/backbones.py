"""
==================================================
 Project/Script Name : backbones.py
 Author             : Shenni Liang
 Created On         : 2026-03-02
 Last Modified By   : Shenni Liang
 Last Modified On   : 2025-03-02
 Version            : 1.0
 Description        : Inference Pipeline for Backbones
==================================================
"""

from torch import nn
from transformers import AutoModel, AutoProcessor, ViTMAEModel, ViTImageProcessor

class EmbryoEncoder(nn.Module):
    def __init__(self, model_type = 'v-jepa', checkpoint_path = None):
        super().__init__()
        if model_type == 'v-jepa':
            # Load pretrained V-JEPA (e.g., from Meta's weights)
            hf_repo = "facebook/vjepa2-vitl-fpc64-256"
            self.backbone = AutoModel.from_pretrained(hf_repo)
            self.processor = AutoProcessor.from_pretrained(hf_repo)
        elif model_type == 'vit-mae':
            # Load pretrained ViT-MAE (e.g., from HuggingFace)
            hf_repo = "facebook/vit-mae-large"
            self.backbone = ViTMAEModel.from_pretrained(hf_repo)
            self.processor = ViTImageProcessor.from_pretrained(hf_repo)

        # Freeze parameters for the benchmark
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def forward(self, images):
        # x is [Batch, Frames, Channels, Height, Width]
        batch_size, frames, channels, height, width = images.shape
        images = images.view(batch_size * frames, channels, height, width)
        print(f"Input images shape: {images.shape}")
        inputs = self.processor(images, return_tensors="pt").to(self.backbone.device)
        outputs = self.backbone.get_vision_features(**inputs)
        print(f"Backbone output shape (before reshape): {outputs.shape}")
        return outputs.view(batch_size, frames, -1)