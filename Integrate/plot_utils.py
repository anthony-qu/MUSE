import scanpy as sc 
import matplotlib.pyplot as plt 
import numpy as np
from scipy.sparse import issparse

def VisUmap(adata,use_rep="X_AAA",cat = None,rows=1,cols=2,main_title = "Main Title",constrained_layout=True,save_dir=None,flag=None):
    if(use_rep not in adata.obsm.keys()):
        assert 1 == 0
    else:
        print("plot umap by {}".format(use_rep))
        sc.pp.neighbors(adata,use_rep = use_rep)
        sc.tl.umap(adata)
        
    fig, axs = plt.subplots(rows, cols, figsize=(6*cols,5*rows),constrained_layout=constrained_layout)
    cnt =0 
    if(rows == 1):
        for j in range(cols):
            sc.pl.umap(adata,color=cat[j],title=cat[j],ax = axs[j],show=False)
    else:
        for i in range(rows):
            for j in range(cols):
                sc.pl.umap(adata,color=cat[cnt],title=cat[cnt],ax = axs[i,j],show=False)
                cnt = cnt+1
    fig.suptitle(main_title)
    if(save_dir is not None):
        plt.savefig(save_dir + flag+ ".png")
    plt.show()

#VisUmap(adata,use_rep="X_uni",cat =["label","sample"],rows=1,cols=2,main_title="batch effect by image",save_dir= save_dir,flag ="AAA")
#VisUmap(adata,use_rep="X_uni",cat =["label","label","sample","sample"],rows=2,cols=2,main_title="batch effect by image")

def plot_library_sizes(adata, bins=50, log_scale=False):
    """
    Plot histogram of library sizes (sum of counts per cell).
    If adata.X is sparse, converts to dense for the sums.
    """
    X = adata.X
    if issparse(X):
        lib_sizes = np.array(X.sum(axis=1)).flatten()
    else:
        lib_sizes = X.sum(axis=1)

    plt.figure(figsize=(6,4))
    plt.hist(lib_sizes, bins=bins, color="steelblue", edgecolor="black")
    if log_scale:
        plt.xscale("log")
    plt.xlabel("Library size (sum per cell)")
    plt.ylabel("Number of cells")
    plt.title("Distribution of library sizes across cells")
    plt.tight_layout()
    plt.show()