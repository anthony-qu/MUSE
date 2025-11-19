import os
import numpy as np
import pandas as pd
from copy import deepcopy
import torch
from torch.utils import data
from torchvision import transforms
import cv2
import scanpy as sc
from utils import  adata_preprocess_pca, adata_preprocess_hvg
import ipdb


class GraphDataset(data.Dataset):
    def __init__(self, adata,gene_mode="pca",image_mode="uni"):
        super(Dataset, self).__init__()
        
        self.label = adata.obs['label'].astype("category").cat.codes.values
        self.n_clusters = 7
        self.spatial = adata.obsm['spatial']
        if(gene_mode =="pca"):
            self.gene = adata.obsm["X_pca"].astype(np.float32).copy()
        if(image_mode =="uni"):
            self.image = adata.obsm["X_uni"].astype(np.float32).copy()
                        
    def __len__(self):
        return self.gene.shape[0]
    
    def __getitem__(self, idx):   
        #ipdb.set_trace()
        xg = self.gene[idx]
        xg = torch.from_numpy(xg)

        xi = self.image[idx]
        xi= torch.from_numpy(xi)

        return xg,xi
      


    