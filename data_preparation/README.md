# Main Datasets

This directory contains the preprocessed interface data derived from the **Q-BioLiP** database, used for training and evaluating **ComIN**.


### 📂 Folder structure


```text
data_preparation/
│
├── pkls/
│   ├── train.pkl
│   ├── val.pkl
│   ├── test.pkl                # i.e., Test_1 set
│   └── ...
│
├── pkls_large/
│   ├── train.pkl
│   ├── val.pkl
│   ├── test.pkl
│   └── ...
│
├── csvs/
│   ├── all_data_split.csv      # Split of Q-BioLiP Main set (before 2024-05-31; sequence non-redundant)
│   │                           # `Test` is used for Test_1 set
│   │
│   └── external_split.csv      # Split of Q-BioLiP Weekly-update set (2024-05-31 ~ 2025-05-30)
│                               # `External` is used for Test_2 set
│
├── README.md
└── ...
```


### 📥 Download

**Due to the large size of the processed `.pkl` files, we host them on [Google Drive](https://drive.google.com/drive/folders/1mlWJZHneRULl50BwBff6weY0Ba6fr-w1?usp=drive_link):**

* `pkls.tar.gz`: Data for ComIN-Base
* `pkls_large.tar.gz`: Data for ComIN-Large

After downloading, use the following commands to uncompress files:

```bash
# Extract ComIN-Base data
tar -zxvf pkls.tar.gz -C ./

# Extract ComIN-Large data
tar -zxvf pkls_large.tar.gz -C ./
```

Each `.pkl` file contains a list of dictionaries, where each entry includes the atomic coordinates, types, and interaction labels for receptor-ligand pairs.
