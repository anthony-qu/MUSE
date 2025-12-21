import argparse
import multiprocessing
import os
import torch
from torch.utils.data import Dataset, ConcatDataset
import pytorch_lightning as pl
from torch.optim import Adam
from torch import nn
import numpy as np

# from impute_by_basic import get_gene_counts, get_embeddings, get_locs
from MSI_utils import read_lines, read_string, save_pickle
from MSI_utils import (
        load_tsv, load_pickle, save_pickle, load_image, save_image,
        read_lines)
from MSI_image import get_disk_mask
from MSI_train import get_model as train_load_model
# from reduce_dim import reduce_dim
from MSI_visual import plot_matrix, plot_spot_masked_image


class FeedForward(nn.Module):

    def __init__(
            self, n_inp, n_out,
            activation=None, residual=False):
        super().__init__()
        self.linear = nn.Linear(n_inp, n_out)
        if activation is None:
            # TODO: change activation to LeakyRelu(0.01)
            activation = nn.LeakyReLU(0.1, inplace=True)
        self.activation = activation
        self.residual = residual

    def forward(self, x, indices=None):
        if indices is None:
            y = self.linear(x)
        else:
            weight = self.linear.weight[indices]
            bias = self.linear.bias[indices]
            y = nn.functional.linear(x, weight, bias)
        y = self.activation(y)
        if self.residual:
            y = y + x
        return y


class ELU(nn.Module):

    def __init__(self, alpha, beta):
        super().__init__()
        self.activation = nn.ELU(alpha=alpha, inplace=True)
        self.beta = beta

    def forward(self, x):
        return self.activation(x) + self.beta


class ForwardSumModel(pl.LightningModule):

    def __init__(self, lr, n_inp, n_out):
        super().__init__()
        self.lr = lr
        self.net_lat = nn.Sequential(
                FeedForward(n_inp, 256),
                FeedForward(256, 256),
                FeedForward(256, 256),
                FeedForward(256, 256))
        self.net_out = FeedForward(
                256, n_out,
                activation=ELU(alpha=0.01, beta=0.01))
        self.save_hyperparameters()

    def inp_to_lat(self, x):
        return self.net_lat.forward(x)

    def lat_to_out(self, x, indices=None):
        x = self.net_out.forward(x, indices)
        return x

    def forward(self, x, indices=None):
        x = self.inp_to_lat(x)
        x = self.lat_to_out(x, indices)
        return x

    def training_step(self, batch, batch_idx):
        x, y_mean = batch
        y_pred = self.forward(x)
        y_mean_pred = y_pred.mean(-2)
        # TODO: try l1 loss
        mse = ((y_mean_pred - y_mean)**2).mean()
        loss = mse
        self.log('rmse', mse**0.5, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.lr)
        return optimizer


class SpotDataset(Dataset):

    def __init__(self, x_all, y, locs, radius):
        super().__init__()
        mask = get_disk_mask(radius)
        x = get_patches_flat(x_all, locs, mask)
        isin = np.isfinite(x).all((-1, -2))
        self.x = x[isin]
        self.y = y[isin]
        self.locs = locs[isin]
        self.size = x_all.shape[:2]
        self.radius = radius
        self.mask = mask

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def show(self, channel_x, channel_y, prefix):
        mask = self.mask
        size = self.size
        locs = self.locs
        xs = self.x
        ys = self.y

        plot_spot_masked_image(
                locs=locs, values=xs[:, :, channel_x], mask=mask, size=size,
                outfile=f'{prefix}x{channel_x:04d}.png')

        plot_spot_masked_image(
                locs=locs, values=ys[:, channel_y], mask=mask, size=size,
                outfile=f'{prefix}y{channel_y:04d}.png')

def list_sample_dirs(root_prefix):
    """
    Return sorted list of subfolders for samples.
    A 'sample' is a directory that contains preprocessed results
    eg cnts.tsv, locs.tsv, he.jpg.
    """
    out = []
    for name in sorted(os.listdir(root_prefix)):
        d = os.path.join(root_prefix, name)
        if not os.path.isdir(d):
            continue
        if (os.path.exists(os.path.join(d, "cnts.tsv")) and
            os.path.exists(os.path.join(d, "locs.tsv")) and
            os.path.exists(os.path.join(d, "he.jpg"))):
            # ensure trailing slash to match your existing path style
            out.append(os.path.join(d, ""))
    return out

    
def get_disk(img, ij, radius):
    i, j = ij
    patch = img[i-radius:i+radius, j-radius:j+radius]
    disk_mask = get_disk_mask(radius)
    patch[~disk_mask] = 0.0
    return patch


def get_patches_flat(img, locs, mask):
    shape = np.array(mask.shape)
    center = shape // 2
    r = np.stack([-center, shape-center], -1)  # offset
    x_list = []
    for s in locs:
        patch = img[
                s[0]+r[0][0]:s[0]+r[0][1],
                s[1]+r[1][0]:s[1]+r[1][1]]
        if mask.all():
            x = patch
        else:
            x = patch[mask]
        x_list.append(x)
    x_list = np.stack(x_list)
    return x_list


def add_coords(embs):
    coords = np.stack(np.meshgrid(
            np.linspace(-1, 1, embs.shape[0]),
            np.linspace(-1, 1, embs.shape[1]),
            indexing='ij'), -1)
    coords = coords.astype(embs.dtype)
    mask = np.isfinite(embs).all(-1)
    coords[~mask] = np.nan
    embs = np.concatenate([embs, coords], -1)
    return embs


def build_spot2pix_from_dataset(ds):
    """
    Reproduce the exact pixels per spot used in SpotDataset.
    Returns ragged index lists and packed arrays.
    """
    H, W = ds.size
    mask = ds.mask                      # (mh, mw) boolean disk
    mh, mw = mask.shape
    cy, cx = mh // 2, mw // 2

    # relative offsets of True entries in the disk
    yy, xx = np.where(mask)
    dy = yy - cy
    dx = xx - cx

    pix_inds = []
    for (i, j) in ds.locs:              # centers used in training
        ii = i + dy
        jj = j + dx
        ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
        inds = (ii[ok] * W + jj[ok]).astype(np.int32)   # linear indexing into HxW grid
        pix_inds.append(inds)

    # pack ragged for efficient storage
    if len(pix_inds) == 0:
        data = np.array([], dtype=np.int32)
        offsets = np.array([0], dtype=np.int64)
    else:
        lens = np.fromiter((a.size for a in pix_inds), dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(lens)))
        data = np.concatenate(pix_inds) if offsets[-1] > 0 else np.array([], dtype=np.int32)

    return data, offsets, (H, W)

def save_spot2pix_from_dataset(ds, out_prefix):
    data, offsets, (H, W) = build_spot2pix_from_dataset(ds)
    counts = np.diff(offsets).astype(np.int32)
    np.savez_compressed(
        f"{out_prefix}spot2pix.npz",
        data=data, offsets=offsets, counts=counts, H=np.int32(H), W=np.int32(W)
    )
# def reduce_embeddings(embs):
#     # cls features
#     cls, __ = reduce_dim(embs[..., :192], 0.99)
#     # sub features
#     sub, __ = reduce_dim(embs[..., 192:-3], 0.90)
#     rgb = embs[..., -3:]
#     embs = np.concatenate([cls, sub, rgb], -1)
#     return embs

def get_gene_counts(prefix, reorder_genes=True):
    cnts = load_tsv(f'{prefix}cnts.tsv')
    if reorder_genes:
        order = cnts.var().to_numpy().argsort()[::-1]
        cnts = cnts.iloc[:, order]
    return cnts


def get_embeddings(prefix):
    embs = load_pickle(f'{prefix}embeddings_integrated.pickle')
    embs = np.concatenate([embs['cls'], embs['rgb']])
    embs = embs.transpose(1, 2, 0)
    return embs


def get_locs(prefix, target_shape=None):
    locs = load_tsv(f'{prefix}locs.tsv')

    # change xy coordinates to ij coordinates
    locs = np.stack([locs['y'], locs['x']], -1)

    # match coordinates of embeddings and spot locations
    if target_shape is not None:
        wsi = load_image(f'{prefix}he.jpg')
        current_shape = np.array(wsi.shape[:2])
        rescale_factor = current_shape // target_shape
        locs = locs.astype(float)
        locs /= rescale_factor

    # find the nearest pixel
    locs = locs.round().astype(int)
    return locs

def get_data(prefix):
    gene_names = read_lines(f'{prefix}gene-names.txt')
    cnts = get_gene_counts(prefix)
    cnts = cnts[gene_names]
    embs = get_embeddings(prefix)
    # embs = embs[..., :192]  # use high-level features only
    # embs = reduce_embeddings(embs)
    locs = get_locs(prefix, target_shape=embs.shape[:2])
    # embs = add_coords(embs)
    return embs, cnts, locs


def get_model_kwargs(kwargs):
    return get_model(**kwargs)


def train_multi_states(datasets, prefix, batch_size, epochs, lr, n_states, device='cuda', load_saved=False):
    """
    Train n_states models on the concatenated dataset, return (model_list, mask_sizes)
    mask_sizes: per-sample number of pixels in the disk mask (for scaling back predictions per sample).
    """
    # concat for training
    concat_ds = ConcatDataset(datasets)

    # keep per-sample mask sizes for scaling y_range later
    mask_sizes = [ds.mask.sum() for ds in datasets]

    model_list = []
    for i in range(n_states):
        state_prefix = f'{prefix}states/{i:02d}/'
        mod = train_load_model(
            model_class=ForwardSumModel,
            model_kwargs=dict(
                n_inp=datasets[0].x.shape[-1],   # same channel count across samples
                n_out=datasets[0].y.shape[-1],  # same gene set across samples
                lr=lr),
            dataset=concat_ds,
            prefix=state_prefix,
            batch_size=batch_size,
            epochs=epochs,
            load_saved=load_saved,
            device=device
        )
        mod.eval()
        model_list.append(mod)

    if device == 'cuda':
        torch.cuda.empty_cache()
    return model_list, mask_sizes
    

def get_model(
        x, y, locs, radius, prefix, batch_size, epochs, lr,
        load_saved=False, device='cuda'):

    print('x:', x.shape, ', y:', y.shape)

    x = x.copy()

    dataset = SpotDataset(x, y, locs, radius)
    dataset.show(
            channel_x=0, channel_y=0,
            prefix=f'{prefix}training-data-plots/')
    model = train_load_model(
            model_class=ForwardSumModel,
            model_kwargs=dict(
                n_inp=x.shape[-1],
                n_out=y.shape[-1],
                lr=lr),
            dataset=dataset, prefix=prefix,
            batch_size=batch_size, epochs=epochs,
            load_saved=load_saved, device=device)
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return model, dataset


def normalize(embs, cnts):

    embs = embs.copy()
    cnts = cnts.copy()

    # TODO: check if adjsut_weights in extract_features can be skipped
    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))
    embs -= embs_mean
    embs /= embs_std + 1e-12

    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= (cnts_max - cnts_min) + 1e-12

    return embs, cnts, (embs_mean, embs_std), (cnts_min, cnts_max)


def normalize_multi(embs_list, cnts_list):
    """
    Compute global embs mean/std across all samples and per-gene min/max across all samples.
    Return normalized copies and the stats.
    """
    # emb stats over valid (finite) locations, concatenate along pixels
    # embs are [H, W, C]
    embs_flat = []
    for embs in embs_list:
        mask = np.isfinite(embs).all(-1)  # HxW
        embs_flat.append(embs[mask])
    embs_all = np.concatenate(embs_flat, axis=0)  # [Npix_total, C]
    embs_mean = np.nanmean(embs_all, axis=0)
    embs_std  = np.nanstd(embs_all, axis=0)

    # per-gene min/max across all spots from all samples
    cnts_all = np.concatenate([c.values for c in cnts_list], axis=0)  # [Nspot_total, G]
    cnts_min = cnts_all.min(axis=0)
    cnts_max = cnts_all.max(axis=0)

    # apply
    embs_norm = []
    for embs in embs_list:
        e = embs.copy()
        e -= embs_mean
        e /= (embs_std + 1e-12)
        embs_norm.append(e)

    cnts_norm = []
    for cnts in cnts_list:
        c = cnts.copy()
        c -= cnts_min
        c /= (cnts_max - cnts_min + 1e-12)
        cnts_norm.append(c)

    return embs_norm, cnts_norm, (embs_mean, embs_std), (cnts_min, cnts_max)

def show_results(x, names, prefix):
    for name in ['CD19', 'MS4A1', 'ERBB2', 'GNAS']:
        if name in names:
            idx = np.where(names == name)[0][0]
            plot_matrix(x[..., idx], prefix+name+'.png')


def predict_and_save_per_sample(model_states, embs_list, cnts_min, cnts_max, mask_sizes, gene_names, prefixes, device='cuda'):
    """
    For each sample:
      - split its embs by rows
      - compute its y_range = (min,max)/mask_size
      - call predict() to save cnts-super/<gene>.pickle into that sample's folder
      - also saves embeddings-gene.pickle per sample (as your predict() already does)
    """
    cnts_range_global = np.stack([cnts_min, cnts_max], axis=-1)  # [G, 2]
    for embs, mask_size, prefix in zip(embs_list, mask_sizes, prefixes):
        batch_size_row = 50
        n_batches_row = embs.shape[0] // batch_size_row + 1
        embs_batches = np.array_split(embs, n_batches_row)
    
        y_range = cnts_range_global / float(mask_size)
        predict(
            model_states=model_states,
            x_batches=embs_batches,
            name_list=gene_names,
            y_range=y_range,
            prefix=prefix,
            device=device
        )
        
def predict_single_out(model, z, indices, names, y_range):
    z = torch.tensor(z, device=model.device)
    y = model.lat_to_out(z, indices=indices)
    y = y.cpu().detach().numpy()
    # y[y < 0.01] = 0.0
    # y[y > 1.0] = 1.0
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y


def predict_single_lat(model, x):
    x = torch.tensor(x, device=model.device)
    z = model.inp_to_lat(x)
    z = z.cpu().detach().numpy()
    return z



def predict(
        model_states, x_batches, name_list, y_range, prefix,
        device='cuda'):

    # states: different initial values for training
    # batches: subsets of observations
    # groups: subsets outcomes

    batch_size_outcome = 100

    model_states = [mod.to(device) for mod in model_states]

    # get features of second last layer
    z_states_batches = [
            [predict_single_lat(mod, x_bat) for mod in model_states]
            for x_bat in x_batches]
    z_point = np.concatenate([
        np.median(z_states, 0)
        for z_states in z_states_batches])
    z_dict = dict(cls=z_point.transpose(2, 0, 1))
    save_pickle(
            z_dict,
            prefix+'embeddings-gene.pickle')
    del z_point

    # predict and save y by batches in outcome dimension
    idx_list = np.arange(len(name_list))
    n_groups_outcome = len(idx_list) // batch_size_outcome + 1
    idx_groups = np.array_split(idx_list, n_groups_outcome)
    for idx_grp in idx_groups:
        name_grp = name_list[idx_grp]
        y_ran = y_range[idx_grp]
        y_grp = np.concatenate([
            np.median([
                predict_single_out(mod, z, idx_grp, name_grp, y_ran)
                for mod, z in zip(model_states, z_states)], 0)
            for z_states in z_states_batches])
        # save all gene's individual pickle
        for i, name in enumerate(name_grp): 
            save_pickle(y_grp[..., i], f'{prefix}cnts-super/{name}.pickle')


def impute(
        embs, cnts, locs, radius, epochs, batch_size, prefix,
        n_states=1, load_saved=False, device='cuda', n_jobs=1):

    names = cnts.columns
    cnts = cnts.to_numpy()
    cnts = cnts.astype(np.float32)

    __, cnts, __, (cnts_min, cnts_max) = normalize(embs, cnts)

    kwargs_list = [
            dict(
                x=embs, y=cnts, locs=locs, radius=radius,
                batch_size=batch_size, epochs=epochs, lr=1e-4,
                prefix=f'{prefix}states/{i:02d}/',
                load_saved=load_saved, device=device)
            for i in range(n_states)]

    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)

    model_list = [out[0] for out in out_list]
    dataset_list = [out[1] for out in out_list]
    mask_size = dataset_list[0].mask.sum()

    # embs[~mask] = np.nan
    cnts_range = np.stack([cnts_min, cnts_max], -1)
    cnts_range /= mask_size

    batch_size_row = 50
    n_batches_row = embs.shape[0] // batch_size_row + 1
    embs_batches = np.array_split(embs, n_batches_row)
    del embs
    predict(
            model_states=model_list, x_batches=embs_batches,
            name_list=names, y_range=cnts_range,
            prefix=prefix, device=device)
    
    # show example genes
    show_results(cnts_pred, names, prefix)

def impute_multi(sample_prefixes, epochs, n_states, batch_size, device='cuda', load_saved=False):
    """
    Train a single model on all samples jointly, then predict per sample.
    """
    # 1) load data
    embs_list = []
    cnts_list = []
    locs_list = []
    radii = []
    for p in sample_prefixes:
        embs, cnts, locs = get_data(p)
        embs_list.append(embs.astype(np.float32))
        cnts_list.append(cnts)  # DataFrame
        locs_list.append(locs)
        factor = 16
        r = int(read_string(f'{p}radius.txt')) / factor
        radii.append(r)

    shared_genes = set.intersection(*[set(c.columns) for c in cnts_list])
    shared_genes = sorted(shared_genes)
    print(f"[info] Found {len(shared_genes)} shared genes across all samples.")
    if not shared_genes:
        raise ValueError("No shared genes across samples — cannot train jointly.")
    cnts_list = [c.loc[:, shared_genes] for c in cnts_list]

    
    # 2) normalize globally (returns lists)
    embs_list, cnts_list_norm, (embs_mean, embs_std), (cnts_min, cnts_max) = normalize_multi(embs_list, cnts_list)

    # 3) build one SpotDataset per sample
    datasets = []
    for embs, cnts_df, locs, r, p in zip(embs_list, cnts_list_norm, locs_list, radii, sample_prefixes):
        ds = SpotDataset(embs, cnts_df.values.astype(np.float32), locs, r)
        # optional quick QC for first gene/channel per sample:
        ds.show(channel_x=0, channel_y=0, prefix=f'{p}training-data-plots/')
        save_spot2pix_from_dataset(ds, p)
        datasets.append(ds)

    # 4) choose batch_size if not provided
    if batch_size is None:
        n_train = sum(len(ds) for ds in datasets)
        batch_size = min(128, max(8, n_train // 16))

    # 5) train n_states on concatenated dataset (save under the *root* prefix of the first sample)
    #    You can also pass a dedicated "run" folder; here we re-use the first sample's prefix container.
    common_prefix = os.path.commonprefix(sample_prefixes)
    if not common_prefix.endswith('/'):
        common_prefix = os.path.dirname(common_prefix) + '/'

    model_states, mask_sizes = train_multi_states(
        datasets=datasets,
        prefix=common_prefix,
        batch_size=batch_size,
        epochs=epochs,
        lr=1e-4,
        n_states=n_states,
        device=device,
        load_saved=load_saved
    )

    # 6) predict & save per sample
    gene_names = cnts_list[0].columns.to_numpy()
    predict_and_save_per_sample(
        model_states=model_states,
        embs_list=embs_list,
        cnts_min=cnts_min, cnts_max=cnts_max,
        mask_sizes=mask_sizes,
        gene_names=gene_names,
        prefixes=sample_prefixes,
        device=device
    )

    # 7) return gene orders for out-of-sample prediction
    return shared_genes


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--epochs', type=int, default=None)  # e.g. 400
    parser.add_argument('--n-states', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--load-saved', action='store_true')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    print("start")
    ################## multi sample workflow ###################
    sample_dirs = list_sample_dirs(args.prefix)
    if not sample_dirs:
        raise RuntimeError(f"No sample subfolders found under {args.prefix}")
    # Use a reasonable global batch size; you can pass None to auto-choose
    global_batch_size = None
    gene_names = impute_multi(
        sample_prefixes=sample_dirs,
        epochs=args.epochs,
        n_states=args.n_states,
        batch_size=global_batch_size,
        device=args.device,
        load_saved=args.load_saved
    )
    
    out_path = os.path.join(args.prefix, "states", "gene-names.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(gene_names) + "\n")
    print(f"[info] Saved pooled gene order to {out_path}")
    
    ################## one sample workflow ###################
    # embs, cnts, locs = get_data(args.prefix)
    # # embs is ndarray of shape h, w, 3075, meaning each superpixel a 3075d vector
    # # cnts is a pd dataframe of shape (n_spot, 3000), spot level gene exp for HVGs
    # # locs is a ndarray of shape (n_spot, 2), x y coord of spots.

    # factor = 16
    # radius = int(read_string(f'{args.prefix}radius.txt'))
    # radius = radius / factor

    # n_train = cnts.shape[0]
    # batch_size = min(128, n_train//16)

    # impute(
    #         embs=embs, cnts=cnts, locs=locs, radius=radius,
    #         epochs=args.epochs, batch_size=batch_size,
    #         n_states=args.n_states, prefix=args.prefix,
    #         load_saved=args.load_saved,
    #         device=args.device, n_jobs=args.n_jobs)


if __name__ == '__main__':
    main()
