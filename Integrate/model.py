import os
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import torch
from torch import nn
#from torchtoolbox.tools import mixup_data, cutmix_data, mixup_criterion
from metrics import  eval_mclust_ari
from loss import NT_Xent, rbf_mmd, NBLoss
from module import LinearBlock,AttentionLayer,EmbeddingNet
from module import GeneEncoder
#import ipdb 
from mnn_utils import create_dictionary_mnn
import itertools
from scipy.sparse import issparse
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from utils import mclust_R
import scanpy as sc 
import matplotlib.pyplot as plt 

from sklearn.metrics import adjusted_rand_score as ari_score
import pickle

#from IPython.core.debugger import set_trace

class MSI(nn.Module):
    def __init__(self, gene_dims=[300,128,64], image_linear=[64,64], projection_dims=[64, 64]):
        super(MSI, self).__init__()
        

        self.gene_encoder = GeneEncoder(hidden_dims=gene_dims)
        self.gene_decoder = EmbeddingNet(in_sz=64,out_sz=3000,emb_szs=[128], ps=0, use_bn=False,actn = nn.ReLU())
        self.gene_decoder_nb = EmbeddingNet(
            in_sz=64,
            out_sz=2*3000,
            emb_szs=[128],
            ps=0,
            use_bn=False,
            actn=nn.ReLU()
        )
        
        self.image_encoder = EmbeddingNet(in_sz=1536,out_sz=64, emb_szs=[512], ps=0, use_bn=False, actn=nn.ReLU())
        self.image_decoder = EmbeddingNet(in_sz=64,out_sz =1536,emb_szs=[512], ps=0, use_bn=False,actn = nn.ReLU())

        self.image_linear = nn.Sequential(OrderedDict([
            (f'image_block{i+1}', LinearBlock(image_linear[i], image_linear[i+1])) for i, _ in enumerate(image_linear[:-1])
        ]))

        self.projector = nn.Sequential(
            nn.Linear(projection_dims[0], projection_dims[0]),
        )
        
        self.atten = AttentionLayer(64, 64)
        self.mse_loss = nn.MSELoss()
        self.nb_loss_fn = NBLoss(eps=1e-10, mean=True)
        
        print(self.gene_encoder)
        print(self.gene_decoder)
        print(self.image_encoder)
        print(self.image_linear)
        print(self.image_decoder)
        print(self.atten)
        print(self.projector)

    def decode_nb(self, zg):
        out = self.gene_decoder_nb(zg)
        eta_mu, eta_theta = torch.split(out, 3000, dim=-1)

        # use CarDec count model activations for NB model.
        mu = torch.clamp(torch.exp(eta_mu), min=1e-5, max=1e6)
        theta = torch.clamp(F.softplus(eta_theta), min=1e-4, max=1e4)
    
        return mu, theta


    def forward_image(self, xi):
        xi = self.image_encoder(xi)        
        xi = self.image_linear(xi)
        hi = self.projector(xi)

        return xi, hi

    def forward_gene(self, x,edge_index):
        xg = self.gene_encoder(x,edge_index)
        hg = self.projector(xg)

        return xg, hg

    def forward(self, genex, edge_index,imagex):
        xg, hg = self.forward_gene(genex,edge_index)
        xi, hi = self.forward_image(imagex)

        return xg, xi, hg, hi
    
    def recon_loss(self, zg, edge_index,xg):
        zg = self.gene_decoder(zg)
        return self.mse_loss(zg, xg)
    
    def recon_loss2(self,zi,xi):
        #ipdb.set_trace()
        zi = self.image_decoder(zi)
        return self.mse_loss(zi,xi)

    def nb_loss(self, zg, cnts_x):
        mu, theta = self.decode_nb(zg)
        return self.nb_loss_fn(cnts_x, (mu, theta))

    def reinit_decoders(self, names=("gene_decoder", "image_decoder")):
        """Reinitialize selected decoder modules with PyTorch default init."""
        def _reset(m):
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        for name in names:
            mod = getattr(self, name, None)
            if mod is None:
                raise AttributeError(f"{name} not found on MSI")
            mod.apply(_reset)


class TrainMSI:
    def __init__(self,w_g2i,w_recon1,w_recon2,network, optimizer, device='cuda'):
        self.network = network
        self.optimizer = optimizer
        self.device = device
        self.w_g2i = w_g2i
        self.w_recon1 = w_recon1
        self.w_recon2 = w_recon2

        self.loss_history = {}

    
    def eval_mclust_refined_ari(self, label, z):
        if z.shape[0] < 1000:
            num_nbs = 4
        else:
            num_nbs = 24
        ari, preds = eval_mclust_ari(label, z, self.n_clusters)
        refined_preds = refine(sample_id=self.sample_id, pred=preds, dis=self.adj_2d, num_nbs=num_nbs)
        ari = adjusted_rand_score(label, refined_preds)
        return ari
        
    def train_counts(self, trainloader, epoch):
        with tqdm(total=len(trainloader)) as t:
            self.network.train()
            train_loss = 0
            train_cnt = 0
            print("epoch={}".format(epoch))
            #ipdb.set_trace()
            for i, batch in enumerate(trainloader):
                
                t.set_description(f'Epoch {epoch} train')
                
                self.optimizer.zero_grad()
                geneX, gene_edge, imageX, hvg_x, cnts_x = batch.x,batch.edge_index,batch.image_x,batch.hvg_x, batch.cnts_x
                
                geneX = geneX.to(self.device)
                gene_edge = gene_edge.to(self.device)
                imageX = imageX.to(self.device)
                # hvg_x = hvg_x.to(self.device) # not used
                cnts_x = cnts_x.to(self.device)
                
                criterion = NT_Xent(geneX.shape[0],temperature=10.0)
                
                zg, hg = self.network.forward_gene(geneX,gene_edge)
                zi, hi = self.network.forward_image(imageX)
                g2i_loss = criterion(hg,hi)*self.w_g2i # fusion loss

                
                comb_emb,_ = self.network.atten(hg,hi)  
                recon_loss_gene = self.network.nb_loss(comb_emb, cnts_x) * 1.0
                recon_loss_img = self.network.recon_loss2(comb_emb, imageX) * 1.0
                recon_loss = recon_loss_gene + recon_loss_img
                
                
                loss = g2i_loss + recon_loss
                loss.backward()
                self.optimizer.step()

                train_cnt += 1
                train_loss += loss.item()

                t.set_postfix(loss=f'{(train_loss/train_cnt):.3f}', 
                              g2i_loss=f'{g2i_loss.item():.3f}', 
                              recon_loss=f'{recon_loss.item():.3f}')
                t.update(1)
    
    def train(self, trainloader, epoch):
        with tqdm(total=len(trainloader)) as t:
            self.network.train()
            train_loss = 0
            train_cnt = 0
            print("epoch={}".format(epoch))
            #ipdb.set_trace()
            for i, batch in enumerate(trainloader):
                
                t.set_description(f'Epoch {epoch} train')
                
                self.optimizer.zero_grad()
                geneX,gene_edge, imageX,hvg_x = batch.x,batch.edge_index,batch.image_x,batch.hvg_x
                
                geneX = geneX.to(self.device)
                gene_edge = gene_edge.to(self.device)
                imageX = imageX.to(self.device)
                hvg_x = hvg_x.to(self.device)
                
                criterion = NT_Xent(geneX.shape[0],temperature=10.0)
                
                zg, hg = self.network.forward_gene(geneX,gene_edge)
                zi, hi = self.network.forward_image(imageX)
                g2i_loss = criterion(hg,hi)*self.w_g2i

                
                comb_emb,_ = self.network.atten(hg,hi)  
                recon_loss1 = self.network.recon_loss(comb_emb,gene_edge,hvg_x) * 1.0
                recon_loss2 = self.network.recon_loss2(comb_emb,imageX)*1.0
                recon_loss = recon_loss1 + recon_loss2
                
                
                #loss = g2i_loss + g2g_loss.detach() + i2i_loss.detach() + recon_loss
                #loss = g2i_loss + g2g_loss + i2i_loss + recon_loss
                
                loss = g2i_loss + recon_loss
                loss.backward()
                self.optimizer.step()

                train_cnt += 1
                train_loss += loss.item()

                t.set_postfix(loss=f'{(train_loss/train_cnt):.3f}', 
                              g2i_loss=f'{g2i_loss.item():.3f}', 
                              recon_loss=f'{recon_loss.item():.3f}')
                t.update(1)
                
    def valid_img_encoding(self, validloader):
        Zi = []
        Hi = []
        self.network = self.network.to(self.device)
        with torch.no_grad():
            with tqdm(total=len(validloader)) as t:
                self.network.eval()

                for i, batch in enumerate(validloader):

                    geneX,gene_edge, imageX = batch.x,batch.edge_index,batch.image_x
                    geneX = geneX.to(self.device)
                    gene_edge = gene_edge.to(self.device)
                    imageX = imageX.to(self.device)

                    zi, hi = self.network.forward_image(imageX)
           

                    Zi.append(zi.detach().cpu().numpy())
                    Hi.append(hi.detach().cpu().numpy())

                Zi = np.vstack(Zi)
                Hi = np.vstack(Hi)

        return Zi, Hi
    
    def valid_recons(self, validloader, epoch=0, mode="mse"):
        R_g = []
        R_i = []
        self.network = self.network.to(self.device)
        with torch.no_grad():
            with tqdm(total=len(validloader)) as t:
                self.network.eval()

                for i, batch in enumerate(validloader):

                    geneX, gene_edge, imageX = batch.x,batch.edge_index,batch.image_x
                    geneX = geneX.to(self.device)
                    gene_edge = gene_edge.to(self.device)
                    imageX = imageX.to(self.device)

                    _,_, hg, hi = self.network(geneX,gene_edge,imageX)
                    comb_emb,alp = self.network.atten(hg,hi)
                    
                    recon_g = self.network.gene_decoder(comb_emb)
                    recon_i = self.network.image_decoder(comb_emb)
                    R_g.append(recon_g.detach().cpu().numpy())
                    R_i.append(recon_i.detach().cpu().numpy())

        
                R_g = np.vstack(R_g)
                R_i = np.vstack(R_i)

        return R_g,R_i


    def valid_recons_nb(self, validloader, epoch=0):
        R_g = []
        R_i = []
        self.network = self.network.to(self.device)
    
        with torch.no_grad():
            with tqdm(total=len(validloader)) as t:
                self.network.eval()
    
                for i, batch in enumerate(validloader):
                    t.set_description(f'Valid (NB) {epoch}')
    
                    geneX, gene_edge, imageX = batch.x, batch.edge_index, batch.image_x
                    geneX = geneX.to(self.device)
                    gene_edge = gene_edge.to(self.device)
                    imageX = imageX.to(self.device)
    
                    # forward to get embeddings
                    _, _, hg, hi = self.network(geneX, gene_edge, imageX)
                    comb_emb, _ = self.network.atten(hg, hi)
    
                    # NB: predicted mean counts (mu) from NB decoder
                    mu, _ = self.network.decode_nb(comb_emb)
                    recon_i = self.network.image_decoder(comb_emb)
    
                    R_g.append(mu.detach().cpu().numpy())
                    R_i.append(recon_i.detach().cpu().numpy())
    
                    t.update(1)
    
            R_g = np.vstack(R_g)
            R_i = np.vstack(R_i)
    
        return R_g, R_i


    def valid2(self,validloader,epoch=0):
        X = []
        alpha=[]
        self.network = self.network.to(self.device)
        with torch.no_grad():
            with tqdm(total=len(validloader)) as t:
                self.network.eval()
                valid_loss = 0
                valid_cnt = 0

                for i, batch in enumerate(validloader):

                    geneX,gene_edge, imageX = batch.x,batch.edge_index,batch.image_x
                    geneX = geneX.to(self.device)
                    gene_edge = gene_edge.to(self.device)
                    imageX = imageX.to(self.device)

                    xg, xi, hg, hi = self.network(geneX,gene_edge,imageX)
                    comb_emb,alp = self.network.atten(hg,hi)
                    criterion = NT_Xent(xg.shape[0])
                    loss = criterion(hg, hi)

                    valid_cnt += 1
                    valid_loss += loss.item()

                    X.append(comb_emb.detach().cpu().numpy())
                    alpha.append(alp.detach().cpu().numpy())

                    t.set_postfix(loss=f'{(valid_loss/valid_cnt):.3f}')
                    t.update(1)
        
                X = np.vstack(X)
                #ipdb.set_trace()
                alpha = np.concatenate(alpha)

        return X,alpha
        

    def fit(self, trainloader, epochs, mode="mse"):
        self.network = self.network.to(self.device)
        print(f"training using {mode}...")
        #set_trace()
        if mode=="mse":
            train_fn = self.train
        elif mode=="nb":
            train_fn = self.train_counts
            
        for epoch in range(epochs):
            train_fn(trainloader, epoch+1)

                
    def integrate_subgraph2(
        self,adata,sub_adata_list, mode="mse",
        w_recon_gene=1.0, w_recon_img=1.0, w_triplet=1.0,
        reinit_decoders=False, 
        trainloader=None,testloader=None,n_epochs=1000, lr=0.0003, key_added='X_comb',
        gradient_clipping=5., weight_decay=0.0001, margin=1.0,random_seed=666, iter_comb=None, knn_neigh=20, Batch_list=None,verbose=True, plot=False
    ):
        section_ids = np.array(adata.obs['sample'].unique())
        self.all_subadata_list = sub_adata_list

        if reinit_decoders: # reinitialize decoder weights
            self.network.reinit_decoders(("gene_decoder", "image_decoder"))

        # Make sure loss history keys exist
        for k in ["total","recon_gene_raw","recon_img_raw","triplet_raw",
                  "recon_gene_w","recon_img_w","triplet_w"]:
            self.loss_history.setdefault(k, [])
        
        optimizer = torch.optim.Adam(self.network.parameters(),lr= lr)
    
        self.network.train()
        print(f'Integration with triplet loss...reconstruction with gene ({mode})')
        for epoch in tqdm(range(n_epochs)):
            if epoch % 100 == 0:
                if verbose:
                    print('Update spot triplets at epoch ' + str(epoch))

                pair_data_list = []
                if iter_comb is None:
                    iter_comb = list(itertools.combinations(range(len(adata.obs["sample"].value_counts())), 2))
                for comb in iter_comb:
                    #print(comb)
                    i, j = comb[0], comb[1]
                    batch_pair = adata[adata.obs['sample'].isin([section_ids[i], section_ids[j]])]
                    print("============before mnn_dict==============")
                    mnn_dict = create_dictionary_mnn(
                        batch_pair, 
                        use_rep='X_uni_global', 
                        batch_name='sample',
                        k=knn_neigh,
                        iter_comb=None, 
                        verbose=0
                    )
                    print("============after mnn_dict==============")
                    
                    batchname_list = batch_pair.obs['sample']
                    cellname_by_batch_dict = dict()
                    for batch_id in range(len(section_ids)):
                        cellname_by_batch_dict[section_ids[batch_id]] = batch_pair.obs_names[
                            batch_pair.obs['sample'] == section_ids[batch_id]].values

                    anchor_list = []
                    positive_list = []
                    negative_list = []
                    for batch_pair_name in sorted(mnn_dict.keys()):  # pairwise compare for multiple batches
                        for anchor in sorted(mnn_dict[batch_pair_name].keys()):
                            anchor_list.append(anchor)
                            #ipdb.set_trace()
                            positive_spot = np.random.choice(sorted(mnn_dict[batch_pair_name][anchor]))
                            #positive_spot = sorted(mnn_dict[batch_pair_name][anchor])[0]
                            positive_list.append(positive_spot)
                            section_size = len(cellname_by_batch_dict[batchname_list[anchor]])
                            negative_list.append(
                                cellname_by_batch_dict[batchname_list[anchor]][np.random.randint(section_size)])
                    

                    if(verbose):
                        pass

                    batch_as_dict = dict(zip(list(batch_pair.obs_names), range(0, batch_pair.shape[0])))
                    anchor_ind = list(map(lambda _: batch_as_dict[_], anchor_list))
                    positive_ind = list(map(lambda _: batch_as_dict[_], positive_list))
                    negative_ind = list(map(lambda _: batch_as_dict[_], negative_list))
                    
                    edge_list_1 = np.nonzero(self.all_subadata_list[i].uns['adj'])
                    max_ind = edge_list_1[0].max()
                    edge_list_2 = np.nonzero(self.all_subadata_list[j].uns['adj'])
                    edge_list_2 = (edge_list_2[0] + max_ind + 1, edge_list_2[1] + max_ind + 1)
                    edge_list = [edge_list_1, edge_list_2]
                    edge_pairs = [np.append(edge_list[0][0], edge_list[1][0]), np.append(edge_list[0][1], edge_list[1][1])]
                    
                    if(issparse(batch_pair.obsm["X_pca"])):
                        pair_data_list.append(Data(edge_index=torch.LongTensor(np.array([edge_pairs[0], edge_pairs[1]])),
                                                anchor_ind=torch.LongTensor(np.array(anchor_ind)),
                                                positive_ind=torch.LongTensor(np.array(positive_ind)),
                                                negative_ind=torch.LongTensor(np.array(negative_ind)),
                                                img_X = torch.FloatTensor(batch_pair.obsm["X_uni_global"].copy()),
                                                x=torch.FloatTensor(batch_pair.obsm["X_pca"].todense()),
                                                hvg_x = torch.FloatTensor(batch_pair.X),
                                                cnts_x=torch.FloatTensor(batch_pair.layers["counts"])))
                    else:
                        pair_data_list.append(Data(edge_index=torch.LongTensor(np.array([edge_pairs[0], edge_pairs[1]])),
                                                anchor_ind=torch.LongTensor(np.array(anchor_ind)),
                                                positive_ind=torch.LongTensor(np.array(positive_ind)),
                                                negative_ind=torch.LongTensor(np.array(negative_ind)),
                                                img_X = torch.FloatTensor(batch_pair.obsm["X_uni_global"].copy()),
                                                x=torch.FloatTensor(batch_pair.obsm["X_pca"]),
                                                hvg_x = torch.FloatTensor(batch_pair.X),
                                                cnts_x=torch.FloatTensor(batch_pair.layers["counts"])))

                pair_loader = DataLoader(pair_data_list, batch_size=1, shuffle=True)

            for batch in pair_loader:
                optimizer.zero_grad()
                batch = batch.to(self.device)
                
                zg, hg = self.network.forward_gene(batch.x,batch.edge_index)
                zi, hi = self.network.forward_image(batch.img_X)
                
                combined_emb,alpha = self.network.atten(hg,hi)
                if mode == "mse":
                    recon_gene = self.network.recon_loss(combined_emb, batch.edge_index, batch.hvg_x)
                elif mode == "nb":
                    recon_gene = self.network.nb_loss(combined_emb, batch.cnts_x) 
                recon_img  = self.network.recon_loss2(combined_emb, batch.img_X)
                

                anchor_arr = combined_emb[batch.anchor_ind,]
                positive_arr = combined_emb[batch.positive_ind,]
                negative_arr = combined_emb[batch.negative_ind,]
                triplet = torch.nn.TripletMarginLoss(margin=margin, p=2, reduction='mean')(anchor_arr, positive_arr, negative_arr)
                

                loss = (w_recon_gene * recon_gene) + (w_recon_img * recon_img) + (w_triplet * triplet)
                
                # save loss components
                self.loss_history["total"].append(loss.item())
                self.loss_history["recon_gene_raw"].append(recon_gene.item())
                self.loss_history["recon_img_raw"].append(recon_img.item())
                self.loss_history["triplet_raw"].append(triplet.item())
                self.loss_history["recon_gene_w"].append((w_recon_gene * recon_gene).item())
                self.loss_history["recon_img_w"].append((w_recon_img * recon_img).item())
                self.loss_history["triplet_w"].append((w_triplet * triplet).item())
                # print(
                #     f"loss={loss.item():.4f} | "
                #     f"recon_gene={recon_gene.item():.4f} (x{w_recon_gene}) | "
                #     f"recon_img={recon_img.item():.4f} (x{w_recon_img}) | "
                #     f"triplet={triplet.item():.4f} (x{w_triplet})"
                # )

                # descent
                loss.backward()
                #torch.nn.utils.clip_grad_norm_(self.network.parameters(), gradient_clipping)
                optimizer.step()

        if plot:
            steps = np.arange(len(self.loss_history["total"]))
        
            fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharex=True)
        
            # 1) total loss
            axes[0].plot(steps, self.loss_history["total"])
            axes[0].set_title("total")
            axes[0].set_xlabel("Iteration")
            axes[0].set_ylabel("Loss")
        
            # 2) recon_gene_w
            axes[1].plot(steps, self.loss_history["recon_gene_w"])
            axes[1].set_title("recon_gene_w")
            axes[1].set_xlabel("Iteration")
        
            # 3) recon_img_w
            axes[2].plot(steps, self.loss_history["recon_img_w"])
            axes[2].set_title("recon_img_w")
            axes[2].set_xlabel("Iteration")
        
            # 4) triplet_w
            axes[3].plot(steps, self.loss_history["triplet_w"])
            axes[3].set_title("triplet_w")
            axes[3].set_xlabel("Iteration")
        
            plt.tight_layout()
            plt.show()
            
    

    
    def test_clustering(self,testloader=None,sub_adata_list=None,save_dir=None,vis=False,num_cluster=6):

        self.network.eval()
        X_comb,alpha = self.valid2(testloader)
        print(X_comb.shape)
        self.adata_joint = sc.AnnData.concatenate(*sub_adata_list)
        self.adata_joint.obsm["combined_emb"]= X_comb  
        self.sample_list = list(self.adata_joint.obs['sample'].unique())
        
        if(vis):
            ######################## gene embedding ###############################
            sc.pp.neighbors(self.adata_joint, use_rep='combined_emb')
            sc.tl.louvain(self.adata_joint)
            sc.tl.umap(self.adata_joint)
            sc.pl.umap(self.adata_joint,color=["label","sample","louvain"],
                       title=["label(combined)","sample(combined)","louvain(combined)"],show=False)
            plt.savefig(save_dir+"combined_umap_embedding.png")
            #ipdb.set_trace()
            louvain_ari_list=[]
            for ad in sub_adata_list:
                sam = ad.obs["sample"].unique()[0]
                
                ad.obs["louvain"] = self.adata_joint[self.adata_joint.obs["sample"] == sam].obs["louvain"].values
                louvain_ari_list.append(np.round(ari_score(ad.obs["label"].values,ad.obs["louvain"]),3))
            
            fig, ax = plt.subplots(len(self.sample_list), 2,figsize=(10*len(self.sample_list),10*len(self.sample_list)))
            idx =0
            for ad in sub_adata_list:
                sc.pl.spatial(ad, color=['label'],title=['true label'], show=False,ax=ax[idx][0])
                sc.pl.spatial(ad, color=['louvain'], title=['louvain(ARI={})'.format(louvain_ari_list[idx])], show=False,ax=ax[idx][1])   
                idx = idx+1
            #plt.legend(fontsize="x-large")
            plt.tight_layout()
            plt.savefig(save_dir+"combined_multi_sample_louvain_spatial.png")  
            plt.show()   
     
            
            mclust_R(self.adata_joint, num_cluster=num_cluster, used_obsm='combined_emb')
            sc.pl.umap(self.adata_joint,color=["label","sample","mclust"],
                       title=["label(combined)","sample(combined)","mclust(combined)"],show=False)
            plt.savefig(save_dir+"combined_umap_mclust_embedding.png")
            
            mclust_ari_list=[]
            for ad in sub_adata_list:
                sam = ad.obs["sample"].unique()[0]
                ad.obs["mclust"] = self.adata_joint[self.adata_joint.obs["sample"] == sam].obs["mclust"].values
                mclust_ari_list.append(np.round(ari_score(ad.obs["label"].values,ad.obs["mclust"]),3))
            
            fig, ax = plt.subplots(len(self.sample_list), 2,figsize=(10*len(self.sample_list),10*len(self.sample_list)))
            idx =0
            for ad in sub_adata_list:
                sc.pl.spatial(ad, color=['label'],title=['true label'], show=False,ax=ax[idx][0])
                sc.pl.spatial(ad, color=['mclust'], title=['mclust(ARI={})'.format(mclust_ari_list[idx])], show=False,ax=ax[idx][1])   
                idx = idx+1
            #plt.legend(fontsize="x-large")
            plt.tight_layout()
            plt.savefig(save_dir+"combined_multi_sample_mclust_spatial.png")  
            plt.show()   
            #ipdb.set_trace()

            louvain_ari_score = ari_score(self.adata_joint.obs["label"].values,self.adata_joint.obs["louvain"])
            print("louvain ari_score ={}".format(louvain_ari_score))
            
            mclust_ari_score = ari_score(self.adata_joint.obs["label"].values,self.adata_joint.obs["mclust"])
            print("mclust ari_score ={}".format(mclust_ari_score))
    
    def get_image_recons(self,validloader):
        pass
        

    def get_embeddings(self, validloader, save_name):

        xg, xi, _  = self.valid(validloader)
        np.save(os.path.join('preds', f'{save_name}_xg.npy'), xg)
        np.save(os.path.join('preds', f'{save_name}_xi.npy'), xi)


    def encode(self, batch):
        xg, xi, spatial, y, _ = batch
        xg = xg.to(self.device)
        xi = xi.to(self.device)
        spatial = spatial.to(self.device)
        xg, xi, hg, hi = self.network(xg, xi, spatial)
        return xg + 0.1 * xi
    
    def save_model(self, ckpt_path):
        torch.save(self.network.state_dict(), ckpt_path)

    def load_model(self, ckpt_path):
        self.network.load_state_dict(torch.load(ckpt_path))
        
        


class MSIImage(nn.Module):
    def __init__(self, msi):
        super().__init__()
        self.image_encoder = msi.image_encoder
        self.image_linear  = msi.image_linear
        self.projector     = msi.projector

    def forward(self, imagex):  # imagex: [N,1536] or [1536]
        if imagex.dim() == 1:
            imagex = imagex.unsqueeze(0)
        zi = self.image_linear(self.image_encoder(imagex))  # [N, 64]
        hi = self.projector(zi)                             # [N, 64]
        return zi, hi

