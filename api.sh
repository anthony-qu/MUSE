#!/bin/bash
set -e

prefix=$1  # e.g. data/demo/

device="cuda"  # "cuda" or "cpu"
pixel_size=0.5  # desired pixel size for the whole analysis
n_genes=3000  # number of most variable genes to impute


# for folder in "${prefix}"*/; do
#     if [ -d "$folder" ] && [ "$(basename "$folder")" != "states" ]; then # need fix later
#         echo "===== Processing $folder ====="

#         # Get raw embeddings
#         if [ -f "${folder}embeddings_hist_rgb.pickle" ]; then
#             echo "Embeddings already exist in ${folder}, skipping feature extraction..."
#         else
#             echo "$pixel_size" > "${folder}pixel-size.txt"

#             python MSI_rescale.py "${folder}" --image

#             python MSI_preprocess.py "${folder}" --image

#             python MSI_extract_features.py "${folder}" --batch_size=384 --device cuda > "${folder}log.txt" 2>&1
#         fi

#         # Update global embeddings
#         python MSI_modify_embeddings.py "${folder}" "Integrate/output/GC1/"

#         python MSI_get_mask.py "${folder}embeddings_hist_rgb.pickle" "${folder}mask-small.png"

#         python MSI_select_genes.py --n-top="${n_genes}" "${folder}cnts.tsv" "${folder}gene-names.txt"

#         python MSI_rescale.py "${folder}" --locs --radius

#         echo "✅ Done with $folder"
        
#     fi
# done

python MSI_impute.py ${prefix} --epochs=400 --device=${device}
python MSI_plot_spots.py ${prefix} --genes ERBB2 CDH1 IGFBP3 COL1A1
python MSI_plot_imputed.py ${prefix} --genes ERBB2 CDH1 IGFBP3 COL1A1


python MSI_cluster.py \
  --root="${prefix}" \
  --method=km \
  --min-cluster-size=20 \
  --n-clusters=25
  # --filter-size=None \ # if set to none, no smoothing will be performed


echo "done"