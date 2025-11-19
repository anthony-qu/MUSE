import os
import random
import numpy as np
import scanpy as sc
import torch
from torch_geometric.loader import DataLoader
import argparse
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from torch_geometric.data import Data
from dataset import Dataset
from model import MSI, TrainMSI
from utils import seed_torch, Cal_Spatial_Net, Batch_Data
import pandas as pd
import warnings
import random
warnings.filterwarnings("ignore")
import scipy 
from scipy.sparse import issparse
from itertools import chain
import numpy 
from plot_utils import VisUmap
seed_torch(537)


################### parameter ##################
print("setting params...")
w_g2i = 1.0
w_recon1 = 1.0
w_recon2 = 1.0
epochs = 100
num_batch_x = 1
num_batch_y = 1
gene_preprocess = "pca"
sample_list =["H1","G2"]

save_dir = "./data/HER2/output/" + "_".join(sample_list)+"/"
if(not os.path.exists(save_dir)):
    os.makedirs(save_dir)

#######################read sample list#########################
print(f"Reading data list {sample_list}...")
adata_list =[] 
for sample in sample_list:
    ad= sc.read(f"./data/HER2/h5ad/uni/{sample}_uni.h5ad")
    adata_list.append(ad)

adata = sc.AnnData.concatenate(*adata_list)
if issparse(adata.X): # coerce adata.X into dense matrix
    print("coercing adata.X to dense matrix")
    adata.X = adata.X.toarray()

#######################Get HVG#########################
print(f"Getting HVG {sample_list}...")
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata = adata[:,adata.var.highly_variable].copy()
print(adata)
sc.tl.pca(adata,n_comps=300)

# use global pca instead of sample-level pca, and keep HVG only
for bid in range(len(sample_list)):
    adata_list[bid].obsm["X_pca"] = adata[adata.obs["sample"]==sample_list[bid]].obsm["X_pca"].copy()
    adata_list[bid] = adata_list[bid][:,adata.var_names].copy()
    adata_list[bid].X = adata[adata.obs["sample"]==sample_list[bid]].X.copy()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')



#######################Create dataset#########################
sub_adata_list = []
for ad in adata_list:
    ad_list = Batch_Data(ad, num_batch_x=num_batch_x, num_batch_y=num_batch_y,
                            spatial_key=['x', 'y'], plot_Stats=True)
    sub_adata_list.append(ad_list)
    
sub_adata_list = list(chain.from_iterable(sub_adata_list)) # flatten

data_list=[]
for sub_adata in sub_adata_list:
    Cal_Spatial_Net(sub_adata, model ="KNN",k_cutoff=4)
    G = sub_adata.uns['adj']
    edgeList = np.nonzero(G)
    if type(sub_adata.obsm["X_pca"]) == np.ndarray:
        data = Data(
            edge_index = torch.LongTensor(np.array([edgeList[0], edgeList[1]])), 
            x = torch.FloatTensor(sub_adata.obsm["X_pca"]),
            image_x = torch.FloatTensor(sub_adata.obsm["X_uni_global"]),
            hvg_x = torch.FloatTensor(sub_adata.X)
        )
    else:
        data = Data(edge_index=torch.LongTensor(np.array(
            [edgeList[0], edgeList[1]])), x=torch.FloatTensor(sub_adata.obsm["X_pca"].todense()),image_x =torch.FloatTensor(sub_adata.obsm["X_uni_global"]))  # .todense()
    data_list.append(data)
    
print(data_list)
train_graphloader = DataLoader(data_list, batch_size=1, shuffle=True)
test_graphloader = DataLoader(data_list, batch_size=1, shuffle=False)

#######################Pretrain modality fusion#########################
print(f"Pretraining {sample_list}...")
network = MSI(gene_dims=[300,128,64], image_linear=[64,64], projection_dims=[64, 64])
optimizer = torch.optim.AdamW(network.parameters(), lr= 0.0003)

trainer = TrainMSI(w_g2i,w_recon1,w_recon2,network, optimizer, device=device)
trainer.fit(train_graphloader, epochs) 

#######################Visualize pretrain#########################
X_comb,_ = trainer.valid2(test_graphloader)
print(X_comb.shape)
adata_full = sc.AnnData.concatenate(*sub_adata_list)
#adata_full.obsm['alpha'] = alpha
adata_full.obsm["X_comb"]= X_comb  
sc.pp.neighbors(adata_full, use_rep='X_comb')
sc.tl.umap(adata_full)
# sc.pl.umap(adata_full,color=["sample","label"])


#######################Sample integration#########################
print(f"Training with triplet loss {sample_list}...")
trainer.integrate_subgraph2(adata= adata_full,sub_adata_list= sub_adata_list,n_epochs=1000)
X_comb,alpha = trainer.valid2(test_graphloader)

R_g,R_i = trainer.valid_recons(test_graphloader)
print(X_comb.shape)
adata_full = sc.AnnData.concatenate(*sub_adata_list)
adata_full.obsm['alpha'] = alpha
print(adata_full)
adata_full.obsm["X_comb"]= X_comb
sc.pp.neighbors(adata_full, use_rep='X_comb')
sc.tl.umap(adata_full)

#######################Visualize integration#########################
print(f"Saving plots {sample_list}...")
sc.pl.umap(adata_full,color=["label","sample"], save=f"{save_dir}integrated.png")

