import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
from MSI_utils import load_pickle, save_image, read_lines, load_image
# from MSI_visual import cmap_turbo_truncated


def plot_super(
        x, outfile, underground=None, truncate=None, vmin=None, vmax=None):

    x = x.copy()
    mask = np.isfinite(x)

    if truncate is not None:
        x -= np.nanmean(x)
        x /= np.nanstd(x) + 1e-12
        x = np.clip(x, truncate[0], truncate[1])

    if vmin is None: vmin = np.nanmin(x)
    if vmax is None: vmax = np.nanmax(x)
    x = (x - vmin) / (vmax - vmin + 1e-12)
    x = np.clip(x, 0, 1)

    cmap = plt.get_cmap('turbo')
    # cmap = cmap_turbo_truncated
    if underground is not None:
        under = underground.mean(-1, keepdims=True)
        under -= under.min()
        under /= under.max() + 1e-12

    img = cmap(x)[..., :3]
    if underground is not None:
        img = img * 0.5 + under * 0.5
    img[~mask] = 1.0
    img = (img * 255).astype(np.uint8)
    save_image(img, outfile)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("prefix", type=str, help="e.g. data/demo/ (folder containing sample subfolders)")
    p.add_argument("--genes", nargs="+", default=None,
                   help="List of gene symbols to plot (space-separated).")
    return p.parse_args()


def main():
    args = parse_args()
    root_prefix = args.prefix.rstrip("/") + "/"

    
    sample_folders = [os.path.join(root_prefix, d) + "/" 
                      for d in os.listdir(root_prefix)
                      if os.path.isdir(os.path.join(root_prefix, d)) and d!="states"]
    print(f"[info] Found {len(sample_folders)} sample folders under {root_prefix}")

    
    # get gene names to plot
    if args.genes is not None and len(args.genes) > 0:
        gene_names = list(args.genes)
    else:
        gene_sets = []
        for sample_dir in sample_folders:
            genes_here = read_lines(f"{sample_dir}gene-names.txt")
            gene_sets.append(set(genes_here))
        gene_names = sorted(set.intersection(*gene_sets)) if gene_sets else []
        if not gene_names:
            # fallback to first sample if intersection is empty
            gene_names = read_lines(f"{sample_folders[0]}gene-names.txt")
    print(f"[info] Will plot {len(gene_names)} genes with global min/max per gene.")

    
    # plot each gene in each sample, but with comparable global min-max
    for gn in gene_names:
        # -------- 1) compute global vmin/vmax for this gene across samples --------
        for sample_dir in sample_folders:
            cnt_file = f"{sample_dir}cnts-super/{gn}.pickle"
            if not os.path.exists(cnt_file):
                continue
            cnts = load_pickle(cnt_file)

            mask_path = f"{sample_dir}mask-small.png"
            if os.path.exists(mask_path):
                mask = load_image(mask_path) > 0
                cnts = cnts.copy()
                cnts[~mask] = np.nan

            # update global range ignoring NaNs
            vmin = np.nanmin(cnts)
            vmax = np.nanmax(cnts)
            print(f"{gn}: global range (vmin={vmin}, vmax={vmax}).")

        
        # -------- 2) plot each sample using the shared vmin/vmax --------
        for sample_dir in sample_folders:
            os.makedirs(f"{sample_dir}cnts-super-plots/", exist_ok=True)
            cnt_file = f"{sample_dir}cnts-super/{gn}.pickle"
            
            if not os.path.exists(cnt_file):
                print(f"[warn] {gn} not found in {cnt_file}, skipping.")
                continue

            cnts = load_pickle(cnt_file)
            mask = load_image(f"{sample_dir}mask-small.png") > 0
            cnts = cnts.copy()
            cnts[~mask] = np.nan

            plot_super(
                cnts,
                f"{sample_dir}cnts-super-plots/{gn}.png",
                vmin=vmin,
                vmax=vmax
            )


if __name__ == '__main__':
    main()