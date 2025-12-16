import os  # for performing operation related to file directories
import re  # (regular expression)for pattern matching
import gc   # (garbage collection) for free garbage data in memeory(unused memory)
import warnings # suppress warning
import numpy as np # for using matrix to avoid loops
import pandas as pd  # for handling csv data
import torch  # library for importing neural network class , function ect
import torch.nn as nn  # class for making neural network
import torch.optim as optim  # optim class for importing optimizer class to make change to weights of model after doing backpropagation
from torch.utils.data import Dataset, DataLoader  # class for handling data and performing operation when Dataloader sends index of image to come here(gpu)
from sklearn.metrics import confusion_matrix  # for finding positive and negative relation
import albumentations as A  # for performing rotation, add gaussian noise etc to image to make training of model more robust
from albumentations.pytorch import ToTensorV2  # to convert image for numpy to tensor after augmen.
import segmentation_models_pytorch as smp  # already discussed
import rasterio # mostly geospatial related data store in raster( raw data stored matrix) to read them we use this library
# from torchgeo.models import ResNet18_Weights
# import timm # pytorch library for transfer learning
from matplotlib import pyplot as plt  # for plotting images
from matplotlib.colors import ListedColormap

from train import extract_id, SSL4EO_MEAN, SSL4EO_STD, OUTPUT_FOLDER, INPUT_FOLDER, BATCH_SIZE, VAL_RATIO, FireDataset, NUM_CLASSES, criterion, val_loader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Define the model architecture
model = smp.Unet(
    encoder_name="resnet50",        # backbone
    encoder_weights=None,           # we donot want to load imagenet dataset weight because it has different mean and variance
    in_channels=3,                  # for 3 bands that have import from sentinel-2
    classes=2                       # number of classes ( background -> 0, fire -> 1)
).to(DEVICE)

# 2.store model pth file into checkpoint with device right device location (cpu or gpu)
checkpoint = torch.load("/content/drive/MyDrive/unet_resnet50_dino_1.pth", map_location=DEVICE)

# checkpoints save {"model": state_dict, "optimizer":, "epoch":}
if "state_dict" in checkpoint:
    model.load_state_dict(checkpoint["state_dict"])
elif "model" in checkpoint:
    model.load_state_dict(checkpoint["model"])
else:
    model.load_state_dict(checkpoint)


def test_model(model, test_loader, device, num_samples=5, ignore_index=255):
    
    # set model to evaluation mode
    model.eval()
    # move model to device
    model.to(device)

    val_loss = 0.0
    # disable gradient calculation for inference
    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            # loss = criterion(outputs, masks)
            # val_loss += loss.item()
            # for ploting purpose we need to move data to cpu because numpy expect data in cpu
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            masks = masks.cpu().numpy()
            imgs = images.cpu().numpy()


            for i in range(len(images)):


                # # Ignore pixels with value 255 in mask
                # mask_plot = np.ma.masked_where(masks[i] == ignore_index, masks[i])
                # pred_plot = np.ma.masked_where(masks[i] == ignore_index, preds[i])
                mask_plot = masks[i]
                pred_plot = preds[i]
                


                # Define custom colormap: class 0 → green, class 1 → red
                cmap = ListedColormap(["green", "red"])

                fig, ax = plt.subplots(1, 3, figsize=(12, 4))

                # Show the first channel as grayscale
                ax[0].imshow(imgs[i][0], cmap='gray')
                ax[0].set_title("Input Image (Channel 0)")
                ax[0].axis('off')

                # Ground truth mask with custom colors
                ax[1].imshow(mask_plot, cmap=cmap, vmin=0, vmax=1)
                ax[1].set_title("Ground Truth")
                ax[1].axis('off')

                # Prediction mask with custom colors
                ax[2].imshow(pred_plot, cmap=cmap, vmin=0, vmax=1)
                ax[2].set_title("Prediction")
                ax[2].axis('off')

                plt.show()



# Use the validation loader as a test loader for visualization
test_loader = val_loader



# Run test and visualize results
test_model(model, test_loader, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), num_samples=40)