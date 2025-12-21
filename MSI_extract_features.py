# python extract_features_UNI.py data/demo/ --device cuda
import os
from time import time
import argparse
import numpy as np
import skimage
import torch
from einops import rearrange, reduce, repeat
from MSI_utils import load_pickle, save_pickle, join, load_image
from torchvision import transforms
import torch.nn.functional as F
import timm
import numpy as np
from PIL import Image
import tqdm
from torch.utils.data import Dataset, DataLoader
from typing import Any, Callable, Dict, Optional, Set, Tuple, Type, Union, List
import pickle


# class PatchDataset(Dataset):
#     def __init__(self, image, patch_size=16, stride=16):
#         self.image = image
#         self.patch_size = patch_size
#         self.stride = stride
#         self.transform = transforms.Compose(
#          [
#           transforms.Resize(224),
#           transforms.CenterCrop(224),
#           transforms.ToTensor(),
#           transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
#          ]
#         )
        
#         self.shape_ori = np.array(image.shape[:2])
#         #self.num_patches = ((self.shape_ori - patch_size) // stride + 1)
#         self.num_patches = ((self.shape_ori + patch_size -1) // stride)
#         self.total_patches = self.num_patches[0] * self.num_patches[1]

#     def __len__(self):
#         return self.total_patches

#     def __getitem__(self, idx):
#         i = (idx // self.num_patches[1]) * self.stride
#         j = (idx % self.num_patches[1]) * self.stride
        
#         # Extract 224x224 patch centered on the 14x14 patch
#         center_i, center_j = i + 8, j + 8
#         start_i, start_j = max(0, center_i - 112), max(0, center_j - 112)
#         end_i, end_j = min(self.shape_ori[0], center_i + 112), min(self.shape_ori[1], center_j + 112)
        
#         patch = self.image[start_i:end_i, start_j:end_j]
        
#         # Pad if necessary to ensure 224x224 size
#         if patch.shape[0] < 224 or patch.shape[1] < 224:
#             padded_patch = np.zeros((224, 224, 3), dtype=patch.dtype)
#             padded_patch[(224-patch.shape[0])//2:(224-patch.shape[0])//2+patch.shape[0], 
#                          (224-patch.shape[1])//2:(224-patch.shape[1])//2+patch.shape[1]] = patch
#             patch = padded_patch
        
#         patch = Image.fromarray(patch.astype('uint8')).convert('RGB')
#         return self.transform(patch), (i, j)


# faster modification, avoid doing PIL conversion
class PatchDataset(Dataset):
    def __init__(self, image, patch_size=16, stride=16):
        self.image = image  # Keep as numpy array (H, W, 3)
        self.patch_size = patch_size
        self.stride = stride
        
        # Pre-calculate normalization constants as tensors for speed
        # ImageNet stats
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        self.shape_ori = np.array(image.shape[:2])
        self.num_patches = ((self.shape_ori + patch_size - 1) // stride)
        self.total_patches = self.num_patches[0] * self.num_patches[1]

    def __len__(self):
        return self.total_patches

    def __getitem__(self, idx):
        i = (idx // self.num_patches[1]) * self.stride
        j = (idx % self.num_patches[1]) * self.stride
        
        # Extract 224x224 patch centered on the 14x14 patch
        center_i, center_j = i + 8, j + 8
        start_i, start_j = max(0, center_i - 112), max(0, center_j - 112)
        end_i, end_j = min(self.shape_ori[0], center_i + 112), min(self.shape_ori[1], center_j + 112)
        
        # 1. Slice Numpy Array
        patch = self.image[start_i:end_i, start_j:end_j]
        
        # 2. Convert to Tensor immediately (normalize to 0-1)
        # Shape becomes (H, W, C) -> (C, H, W)
        patch_t = torch.from_numpy(patch).float().permute(2, 0, 1) / 255.0
        
        # 3. Pad if necessary (using fast PyTorch padding)
        _, h, w = patch_t.shape
        if h < 224 or w < 224:
            pad_h = 224 - h
            pad_w = 224 - w
            # Padding format: (left, right, top, bottom)
            padding = (pad_w//2, pad_w - pad_w//2, pad_h//2, pad_h - pad_h//2)
            patch_t = F.pad(patch_t, padding, value=0)
            
        # 4. Normalize (using pre-calculated tensors)
        patch_t = (patch_t - self.mean) / self.std
        
        return patch_t, (i, j)



def create_model(local_dir):
    timm_kwargs = {
       'model_name': 'vit_giant_patch14_224',
       'img_size': 224, 
       'patch_size': 14, 
       'depth': 24,
       'num_heads': 24,
       'init_values': 1e-5, 
       'embed_dim': 1536,
       'mlp_ratio': 2.66667*2,
       'num_classes': 0, 
       'no_embed_class': True,
       'mlp_layer': timm.layers.SwiGLUPacked, 
       'act_layer': torch.nn.SiLU, 
       'reg_tokens': 8, 
       'dynamic_img_size': True,
       'global_pool':''
      }
    model = timm.create_model(**timm_kwargs)
    model.load_state_dict(torch.load(os.path.join(local_dir, "pytorch_model.bin"), map_location="cpu"), strict=False)
    return model

# @torch.inference_mode()
# def extract_features(model, batch):
#     # Get 224-level embedding
#     feature_emb = model(batch)
    
#     # Get 16-level embedding
#     _, intermediates = model.forward_intermediates(batch, return_prefix_tokens=False)
#     patch_emb = intermediates[-1]  # Use the last intermediate output
#     del intermediates
#     return feature_emb, patch_emb

@torch.inference_mode()
def extract_features(model, batch):
    """
    Optimized feature extraction:
    1. Runs forward_features ONCE.
    2. Handles token slicing manually to avoid running the model twice.
    """
    # ViT Giant Output shape: [Batch, Num_Tokens, Embed_Dim]
    # Num_Tokens = 1 (CLS) + 8 (Registers) + 256 (16x16 Patches) = 265
    
    features = model.forward_features(batch)
    
    cls_token = features[:, 0, :] # [B, 1536]

    spatial_tokens = features[:, 9:, :] # [B, 256, 1536]
    spatial_grid = spatial_tokens.view(spatial_tokens.shape[0], 16, 16, 1536)
    center_token = spatial_grid[:, 7, 7, :] # [B, 1536]

    return cls_token, center_token


def get_data(prefix):
    img = load_image(f'{prefix}he.jpg')
    return img



def save_embeddings(x, outfile):
    print('Saving embeddings...')
    t0 = time()
    save_pickle(x, outfile)
    print(int(time() - t0), 'sec')
    print('Embeddings saved to', outfile)



def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=8)

    args = parser.parse_args()
    return args




def main():
    args = get_args()

    np.random.seed(0)
    torch.manual_seed(0)

    # 1. load preprocessed image data
    he = get_data(prefix=args.prefix)
    dataset = PatchDataset(he)
    save_pickle(dataset.num_patches, f'{args.prefix}num_patches.pickle')
    dataloader = DataLoader(dataset, shuffle=False, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)

    # 2. create model from loacal dir UNI-2
    local_dir = "/project/Mimic/AQ/code/MSI/assets/ckpts/uni2-h"
    model = create_model(local_dir)
    device = torch.device(args.device)
    model = model.to(device)
    model.eval()
    try:
        print("Compiling model...")
        model = torch.compile(model)
    except Exception as e:
        print(f"Could not compile model (old PyTorch version?): {e}")
    
    
    # 3. Get super-pixel level embeddings 
    patch_embeddings = []

    with torch.cuda.amp.autocast(dtype=torch.float16):
        for batch_idx, (patches, positions) in enumerate(tqdm.tqdm(dataloader, total=len(dataloader))):
            patches = patches.to(device, non_blocking=True)
        
            cls_batch, center_batch = extract_features(model, patches) 
        
            combined = torch.cat([cls_batch, center_batch], dim=1)  # [B, 3072]
            patch_embeddings.append(combined.cpu().numpy())
        
        
    emb = np.concatenate(patch_embeddings, axis=0)
    a = dataset.num_patches[0] 
    b = dataset.num_patches[1]
    emb_mat = emb.reshape(a, b, 3072).transpose(2, 0, 1)  
    print(emb_mat.shape) 
    
    
    
    rgb = np.stack([
        reduce(
            he[..., i].astype(np.float16) / 255.0,
            '(h1 h) (w1 w) -> h1 w1', 'mean',
            h=16, w=16).astype(np.float32)
        for i in range(3)])

    embs = dict(
        cls=emb_mat,
        rgb=rgb
    )
    # save_embeddings(embs, args.prefix + 'embeddings-hist.pickle')
    save_embeddings(embs, args.prefix + 'embeddings_hist_rgb.pickle')




if __name__ == '__main__':
    main()
