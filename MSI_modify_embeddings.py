import os
import argparse
import pickle
import numpy as np
import torch
from MSI_utils import save_pickle


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("prefix", help="Path to a sample folder ending with /")
    p.add_argument("output_path", help="Path to Integrator output")
    return p.parse_args()


def integrate_global(image_model_path, emb_global):
    """
    image_model_path: path to the trained image integrator model .pt

    takes embedding's global part, feed into image integrator model to remove batch effect.

    return batch-corrected global features 64xHxW
    """
    # load integrator model
    model = torch.jit.load(image_model_path).eval()

    # load raw embeddings
    H, W = emb_global.shape[1], emb_global.shape[2]
    cls_global = emb_global.reshape(1536, H*W).T

    # update raw embeddings
    with torch.no_grad():
        zi, hi = model(torch.from_numpy(cls_global).float())
    hi_reshaped = hi.detach().cpu().numpy().T.reshape(64, H, W)
    # super_block = cls[1536:] 
    # cls_new = np.concatenate([hi_reshaped, super_block], axis=0)
    # print(cls_new.shape)
    # emb["cls"] = cls_new
    
    return hi_reshaped


def downscale_local(emb_local, n_out=64):
    """
    emb_local: local embedding, shape = [1536, H, W]
    Perform PCA (via SVD) to reduce 1536 → n_out dims.
    Returns array of shape [n_out, H, W].
    """
    C, H, W = emb_local.shape
    assert C == 1536, f"Expected 1536 channels, got {C}"
    X = emb_local.reshape(C, H * W).T    # [H*W, 1536]

    # PCA
    mean = X.mean(axis=0, dtype=np.float64)
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)   # Vt shape: [1536, 1536]
    k = min(n_out, Vt.shape[0])
    Vt_k = Vt[:k]                   # [k, 1536]
    Z = Xc @ Vt_k.T                 # [H*W, k]
    Z_img = Z.T.reshape(k, H, W)

    return Z_img.astype(np.float32)

def main():
    args = get_args()
    np.random.seed(537)
    torch.manual_seed(537)

    image_model_path = os.path.join(args.output_path, "MSI_image_net.pt")
    with open(f"{args.prefix}embeddings_hist_rgb.pickle", "rb") as f:
        emb_raw = pickle.load(f)
    emb = {
        "cls-global": emb_raw["cls"][:1536],   # [1536, H, W]
        "cls_local":  emb_raw["cls"][1536:],   # [1536, H, W]
        "rgb":        emb_raw["rgb"]           # [3, H, W] 
    }

    emb_global = integrate_global(image_model_path, emb["cls-global"])   # [64, H, W]
    emb_local  = downscale_local(emb["cls_local"], n_out=64)             # [64, H, W]
    print("global:", emb_global.shape, "local:", emb_local.shape, "rgb:", emb["rgb"].shape)

    emb_mod = {
        "cls": np.concatenate([emb_global, emb_local], axis=0),  # [128, H, W]
        "rgb": emb["rgb"]
    }

    # save 
    save_pickle(emb_mod, f"{args.prefix}embeddings_integrated.pickle")

if __name__ == '__main__':
    main()