# Afin de développer et debugger votre module python vous povez utiliser ce notebook et les tests qui sont proposés.
%load_ext autoreload
%autoreload 2
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import itertools

from torch import nn
from torch.utils.data import DataLoader
from DeepGeol.deepgeol import UNet, get_crop_list, GeoSet, c, Utils
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import pandas as pd
import torch
import gc

# Libérer la mémoire
torch.cuda.empty_cache()
gc.collect()

# === CONFIG ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

data_path   = "/projects/m26043/data/mnt/"
mask_path   = "/projects/m26043/data/masks/"

loss_fn = torch.nn.BCELoss() # Car utilisation d'une sigmoid dans les forwards du U-net


# 70% Train / 15% Val / 15% Test
'''
df_train_temp, df_val_temp, df_dev_temp = get_crop_list(data_path, mask_path)

all_data_df = pd.concat([df_train_temp, df_val_temp, df_dev_temp], ignore_index=True)
training_df, temp_df = train_test_split(all_data_df, test_size=0.30, random_state=42)
validation_df, dev_df = train_test_split(temp_df, test_size=0.50, random_state=42)
'''

# Si plus d'une image. Split 60% Train / 20% Eval / 20% Test
training_df, validation_df, dev_df = get_crop_list(
    data_path=data_path,
    mask_path=mask_path,
    window_size=(512, 512),
    stride=(256, 256),
    train_val_dev=(0.7, 0.15, 0.15),
    splitting_mode='safe_images'
)


training_df = training_df.reset_index(drop=True)
validation_df = validation_df.reset_index(drop=True)
dev_df = dev_df.reset_index(drop=True)

print(f"Nouveau Split : {len(training_df)} (Train) / {len(validation_df)} (Validation) / {len(dev_df)} (Test)")

training_data = GeoSet(training_df, data_path, mask_path, 512)
validation_data = GeoSet(validation_df, data_path, mask_path, 512)
test_data = GeoSet(dev_df, data_path, mask_path, 512)

# Création des dataloaders
train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True, num_workers=4)
evaluation_dataloader = DataLoader(validation_data, batch_size=64, shuffle=False, num_workers=4)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=False, num_workers=4)


# === Parametre du GridSearch ===
batch_norm_options = [False, True]
dropout_options = [False, 0.25, 0.5]
kernel_size_options = [1, 2, 3, 5, 7]
attention_options = [False, True]
hidden_channels_options = [
    [64, 128, 256],
    [64, 128, 256, 512],
    [64, 128, 256, 512, 1024],
    [64, 128, 256, 512, 1024, 2048]
]

# ===Creation des combinaisons ===
all_combinations = list(itertools.product(
    dropout_options,
    kernel_size_options,
    attention_options,
    hidden_channels_options,
    batch_norm_options
))

print(f"Nombre total de configurations générées : {len(all_combinations)}\n")

configs = []
for  drop, ks, att, hc,bn in all_combinations:
    configs.append({
        "batch_norm": bn,
        "dropout": drop,
        "kernel_size": ks,
        "attention": att,
        "hidden_channels": hc,
        "input_channels": 1,
        "n_classes": 1
    })

configs_to_run = configs

print(f"\nLancement du Grid Search sur {len(configs_to_run)} configuration(s)...")

results = Utils.run_grid_search(
    configs=configs_to_run,
    UNetClass=UNet,
    train_loader=train_dataloader,
    val_loader=evaluation_dataloader,
    test_loader=test_dataloader,
    loss_fn=loss_fn,
    device=device,
    metric_fn=c,
    epochs=10,
    verbose=False,
    export=False,
    export_dir = "Gridsearch0",
    save=False
)

results_sorted = sorted(results, key=lambda x: x["quality"] / (x["loss"] + 1e-9))

print("\nMeilleur Config :")
print(f"Qualité (Test) : {results_sorted[-1]['quality']:.2f}")
print(f"Loss (Train)   : {results_sorted[-1]['loss']:.4f}")
print("Paramètres     :")
for key, value in results_sorted[-1]['config'].items():
    print(f"  - {key}: {value}")