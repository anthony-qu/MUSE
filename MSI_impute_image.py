import argparse, os, re, numpy as np, torch
from pathlib import Path
from torch.utils.data import Dataset
from MSI_impute import (
    get_embeddings,            # returns H x W x C np.array
    predict_and_save_per_sample,
    ForwardSumModel,
)
from MSI_utils import read_string, read_lines
from MSI_image import get_disk_mask
from MSI_train import get_model as train_load_model

# ---------- helpers ----------
def list_sample_dirs(root_prefix: str):
    """Return sorted list of subfolders treated as samples (no cnts/locs checks)."""
    out = []
    for name in sorted(os.listdir(root_prefix)):
        d = os.path.join(root_prefix, name)
        if os.path.isdir(d):
            # ensure trailing slash
            out.append(os.path.join(d, ""))
    return out

def _find_state_dirs(states_path: str):
    xs = []
    for name in os.listdir(states_path):
        if os.path.isdir(os.path.join(states_path, name)) and re.fullmatch(r"\d{2}", name):
            xs.append(int(name))
    xs.sort()
    return xs

class _TinyShapeDataset(Dataset):
    """Minimal dataset so train_load_model can initialize and load checkpoints."""
    def __init__(self, n_inp: int, n_out: int, n=8):
        self.n_inp = n_inp; self.n_out = n_out; self.n = n
    def __len__(self): return self.n
    def __getitem__(self, idx):
        # x: [P, C], y_mean: [G]; shapes just need to be consistent
        x = torch.zeros((32, self.n_inp), dtype=torch.float32)
        y = torch.zeros((self.n_out,), dtype=torch.float32)
        return x, y

def _load_states(states_path, n_states, n_inp, n_out, device):
    ds_shape = _TinyShapeDataset(n_inp, n_out)
    mods = []
    for i in range(n_states):
        state_prefix = os.path.join(states_path, f"{i:02d}/")
        mod = train_load_model(
            model_class=ForwardSumModel,
            model_kwargs=dict(n_inp=n_inp, n_out=n_out, lr=1e-4),
            dataset=ds_shape,
            prefix=state_prefix,
            batch_size=8,
            epochs=0,          # load only
            load_saved=True,
            device=device
        )
        mod.eval()
        mods.append(mod)
    if device == "cuda":
        torch.cuda.empty_cache()
    return mods


def _load_gene_names(states_path: str, sample_dirs):
    # prefer canonical list in states_path
    f = os.path.join(states_path, "gene-names.txt")
    if os.path.exists(f):
        return np.array(read_lines(f))
    # fallback to first sample if available
    for p in sample_dirs:
        g = os.path.join(p, "gene-names.txt")
        if os.path.exists(g):
            return np.array(read_lines(g))
    raise RuntimeError("gene-names.txt not found under states_path or samples.")

def _compute_embs_stats(embs_list):
    # stack valid pixels across samples, compute per-channel mean/std
    xs = []
    for e in embs_list:
        m = np.isfinite(e).all(-1)
        xs.append(e[m])
    X = np.concatenate(xs, axis=0) if xs else np.zeros((1, embs_list[0].shape[-1]))
    return np.nanmean(X, axis=0), np.nanstd(X, axis=0)

def _load_cnts_minmax_from_tsv(path, gene_names):
    import pandas as pd
    df = pd.read_csv(path, sep="\t", header=None, names=["gene","min","max"])
    m = df.set_index("gene").reindex(gene_names)
    if m.isna().any().any():
        missing = list(m[m.isna().any(1)].index)
        raise ValueError(f"Missing genes in --cnts-minmax-tsv: {missing[:5]} ...")
    return m["min"].to_numpy(), m["max"].to_numpy()

# def _mask_size_from_radius_txt(sample_prefix: str, factor: int = 16):
#     r = float(read_string(os.path.join(sample_prefix, "radius.txt")))
#     r = r / factor
#     mask = get_disk_mask(r)
#     return int(mask.sum())

def _ensure_outdirs(sample_prefixes):
    for p in sample_prefixes:
        os.makedirs(os.path.join(p, "cnts-super"), exist_ok=True)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", type=str, help="Root directory containing per-sample folders")
    ap.add_argument("--states-path", type=str, required=True,
                    help="Folder holding trained states (contains 00/,01/,...)")
    ap.add_argument("--device", type=str, default="cuda")
    
    ap.add_argument("--default-min", type=float, default=0.0,
                    help="Fallback per-gene min when no TSV/stats (default 0.0)")
    ap.add_argument("--default-max", type=float, default=1.0,
                    help="Fallback per-gene max when no TSV/stats (default 1.0)")
    args = ap.parse_args()

    sample_dirs = list_sample_dirs(args.prefix)
    if not sample_dirs:
        raise RuntimeError(f"No sample subfolders found under {args.prefix}")

    # 1) gene list (order must match training)
    gene_names = _load_gene_names(args.states_path, sample_dirs)
    G = len(gene_names)

    # 2) load embeddings per sample (no cnts / locs required)
    embs_list = []
    for p in sample_dirs:
        e = get_embeddings(p).astype(np.float32)     # H x W x C
        embs_list.append(e)

    # 3) normalization stats

    # compute from current data
    embs_mean, embs_std = _compute_embs_stats(embs_list)
    # apply embs normalization
    embs_list = [(e - embs_mean) / (embs_std + 1e-12) for e in embs_list]

    # 4) per-gene min/max (for y_range); divide by mask_size later
    cnts_min = np.full((G,), args.default_min, dtype=np.float32)
    cnts_max = np.full((G,), args.default_max, dtype=np.float32)

    # 5) mask_size per sample from radius.txt (no locs needed)
    mask_sizes = [1.0 for _ in sample_dirs] 

    # 6) load trained states
    state_ids = _find_state_dirs(args.states_path)
    if not state_ids:
        raise RuntimeError(f"No state folders like 00/,01/ found under {args.states_path}")
    # infer shapes for loader
    C = embs_list[0].shape[-1]
    n_inp = C
    n_out = G
    model_states = _load_states(args.states_path, len(state_ids), n_inp, n_out, args.device)

    # 7) ensure output dirs
    _ensure_outdirs(sample_dirs)

    # 8) predict per sample; this will save <sample>/cnts-super/<gene>.pickle
    predict_and_save_per_sample(
        model_states=model_states,
        embs_list=embs_list,
        cnts_min=cnts_min, cnts_max=cnts_max,
        mask_sizes=mask_sizes,
        gene_names=gene_names,
        prefixes=sample_dirs,
        device=args.device
    )

if __name__ == "__main__":
    main()