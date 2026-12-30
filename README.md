# ComIN: Common Interface Network for Multi-domain Biomolecular Interaction Learning

## 🖼️ Overview of ComIN

**ComIN** is a universal framework that learns biomolecular interface representations via contrastive learning on interface atom graphs, jointly trained on **protein-protein, protein-[peptide](https://beta.nih.gov/genetics-glossary/Peptide), and protein-small molecule interactions**. ComIN uses a geometry-aware VisNet encoder to extract invariant representations from atomic graphs of receptor-ligand interfaces, optimized via InfoNCE loss to discriminate binding patterns.

![overview](./assets/overview_comin.jpg)

## 🛠️ Dependency

You can install the environment using `env.yaml`/`requirements.txt` or manually follow these steps:
- Installing the packages will take ~20 minutes with an internet speed of 24 Mbps.

```bash
# Create and activate environment
conda create -n graph python=3.8
conda activate graph

# Basic packages
pip install pandas==2.0.3 numpy==1.24.4 scikit-learn tqdm scipy==1.10.1 biopython==1.81

# PyTorch (CUDA 11.8)
pip install torch==2.1.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install pytorch-lightning==2.4.0

# PyG extensions
pip install torch_scatter torch_cluster -f https://pytorch-geometric.com/whl/torch-2.1.1+cu118.html
pip install torch-geometric

# Plotting and notebooks
pip install matplotlib seaborn jupyter notebook

# Structural tools
pip install freesasa
conda install mmseqs2=17.* -c conda-forge -c bioconda
pip install rdkit-pypi==2022.9.5
```

**Hardware and software requirements:**

ComIN is Linux-compatible (tested on Ubuntu 18.04) and can be reproduced on a standard computer with a single modern GPU (e.g., 24GB VRAM).

## 🧬 Data

**Main Datasets**

* Main datasets are curated from the sequence non-redundant set of [**Q-BioLiP**](https://yanglab.qd.sdu.edu.cn/Q-BioLiP/). See `data_preparation` folder.

* `data_preparation/pkls`: Data for **ComIN-Base** (4.5 Å proximity threshold).

* `data_preparation/pkls_large`: Data for **ComIN-Large** (6.0 Å proximity threshold).


**Downstream Datasets**
* Processed data for downstream tasks, sourced from [LIT-PCBA](http://drugdesign.unistra.fr/LIT-PCBA), [HLA3DB](https://hla3db.research.chop.edu/), [CPset](https://github.com/huifengzhao/CPSet), and [SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab). See `downstream_data` folder.

> Due to size limits, they are hosted on [Google Drive](https://drive.google.com/drive/folders/1KrgG2m8iTtAtnK1rA_KZ3FVS7P8yYEzS?usp=sharing).

## 🚀 Training

All source code and configurations are located in the `src` directory.

* `src/configs/`: YAML files for model hyperparameters.
* `src/scripts/`: Training via `bash train.sh`.

Trained weights are stored in the `ckpts` directory.

| Model | Configuration | Checkpoint Path | 
| --- | --- | --- |
| **ComIN-Base** | `src/configs/train.yaml` | `ckpts/default` |
| **ComIN-Large** | `src/configs/train_large.yaml` | `ckpts/large` | 



## 📊 Evaluation

### General Interaction Prediction

To evaluate the model on the Test sets:

```bash
cd src/scripts
bash test.sh
```

- It will take ~2 minutes to run the evaluation for protein--peptide and obtain AUROC/AUPR results.

### Downstream Applications

We provide notebooks in `downstream_tasks` folder for specialized evaluations:

1. **Protein-small molecule**
    - Pocket classification: [`classify_mol_pocket.ipynb`](downstream_tasks/classify_mol_pocket.ipynb)
    - Virtual screening (LIT-PCBA): [`vs-pcba.ipynb`](downstream_tasks/vs-pcba.ipynb)

2. **Protein-peptide**
    - **Peptide-HLA** binding prediction (HLA3DB): [`classify-HLA3DB.ipynb`](downstream_tasks/classify-HLA3DB.ipynb)
    - **Cyclic peptide** target region prediction (CPset): [`rank-nontarget_CPSet.ipynb`](downstream_tasks/rank-nontarget_CPSet.ipynb)

3. **Protein-protein**
    - **Antibody-antigen** epitope identification (SAbDab): [`rank-nonepi_SAbDab.ipynb`](downstream_tasks/rank-nonepi_SAbDab.ipynb)



## 🧪 ComINdex - A search engine with ComIN embeddings
![overview_comindex](./assets/overview_comindex.jpg)

ComINdex is a million-scale vector database of biomolecular interfaces with ComIN-generated embeddings (representations), enabling sub-millisecond retrieval of interacting interfaces. Given a known target interface, it can discover potential binders via similarity search. 

😁 Try it on our web server: [http://www.ustc-ai4immu.com/comindex](http://www.ustc-ai4immu.com/comindex)
<!-- - Or you could clone the [ComINdex-server](https://github.com/Jiadong001/ComINdex-server) repository and deploy the service on your local host. -->



<!-- ## 📝 Citation

If you find our work useful, please consider citing:

```latex
@article{Lu2025ComIN,
  title={Common Interface Network for Multi-domain Biomolecular Interaction Learning},
  author={Lu, et al.},
  journal={bioRxiv},
  year={2026}
```
} -->



## 👍 Acknowledgements

We thank the developers and maintainers of the public biological databases and datasets that enabled this work, including:

- [Q-BioLiP database](https://yanglab.qd.sdu.edu.cn/Q-BioLiP/Download/)
- [LIT-PCBA benchmark data](http://drugdesign.unistra.fr/LIT-PCBA)
- [HLA3DB](https://hla3db.research.chop.edu/)
- [CPSet](https://github.com/huifengzhao/CPSet)
- [SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab)
