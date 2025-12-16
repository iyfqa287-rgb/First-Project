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

# ================== CONFIG ==================
OUTPUT_FOLDER = "/content/drive/MyDrive/Single_band_data/output" # contains target output
INPUT_FOLDER = "/content/drive/MyDrive/Single_band_data/input"   # contains tensors of 3 bands
BATCH_SIZE = 22
EPOCHS = 8
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" # to change device
NUM_CLASSES = 2       # background, fire
IN_CHANNELS = 3       # 3 bands Red, Green, NIR(Near-Infrared)
VAL_RATIO = 0.12

df = pd.DataFrame(columns=['total_loss', 'val_loss', 'miou', 'acc'] +
                  [f'class_{i}_iou' for i in range(NUM_CLASSES)])


# Sentinel-2 SSL4EO DINO mean/std (approx for R,G,NIR)
SSL4EO_MEAN = [0.139, 0.128, 0.300]
SSL4EO_STD = [0.055, 0.048, 0.077]


# it is using to extract id from filename using regex
# i have put name as pre_multiband_1.tif then it will extract 1 from it
def extract_id(filename):
    # to find first occurrence of digit in filename
    match = re.search(r'(\d+)', filename)
    return match.group(1) if match else None

# it creates dictionary of input and output files with id as key and full path as value
# it is used to ensure that match one will remain in dataset
# {"123" : "/path/to/pre_multiband_123.tif"}
input_dict = {extract_id(f): os.path.join(INPUT_FOLDER, f)
              for f in os.listdir(INPUT_FOLDER) if f.endswith(".tif")}
output_dict = {extract_id(f): os.path.join(OUTPUT_FOLDER, f)
               for f in os.listdir(OUTPUT_FOLDER) if f.endswith(".tif")}

# Now it will take intersection of both by converting into set and then sorting it to maintain order
common_ids = sorted(set(input_dict.keys()) & set(output_dict.keys()))

# creating final list of input and output files
# it is creating list of file ids so when dataloader send index it will come here and get correct files from both target and input using that index
input_files = [input_dict[i] for i in common_ids]
output_files = [output_dict[i] for i in common_ids]


# it is to produce error if count of input and output files are not same
assert len(input_files) == len(output_files), "Input/Output file count mismatch!"
print(f"Matched {len(input_files)} input-output pairs")



# Here we are creating custom Daatset class that will alllow us to perform operation when dataloader send index of image to come here
class FireDataset(Dataset):
    def __init__(self, input_files, output_files, transforms=None):
        self.input_files = input_files
        self.output_files = output_files
        self.transforms = transforms

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, idx):
        # stored raster file is opened using rasterio and read function is used to read specific bands
        with rasterio.open(self.input_files[idx]) as src:
            # reads bands 1,2,3 and resize to 448x448 and convert to float32
            # reason to read bands 1,2,3 not 0, 1, 2 is because in rasterio band indexing starts from 1 not 0
            img = src.read([1,2,3], out_shape=(3, 448, 448)).astype(np.float32)
        
        # it make change like (3,448,448) to (448,448,3) because albumentation expect image in that format
        img = np.transpose(img, (1, 2, 0))
        

        # reading mask that contains fire -> 1 and background -> 0
        with rasterio.open(self.output_files[idx]) as src:
            mask = src.read(1, out_shape=(448, 448)).astype(np.int64)
       
        # now perofrm augmentation if any
        if self.transforms:
            augmented = self.transforms(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        return img, mask

# defining augmentations using albumentations
# we have these augmentations only on training data reason using because we donot know about how aug will affect the input data then what should be the output
train_transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=30, p=0.5),
    A.Normalize(mean=SSL4EO_MEAN, std=SSL4EO_STD),
    ToTensorV2()
], is_check_shapes=False)

val_transforms = A.Compose([
    A.Normalize(mean=SSL4EO_MEAN, std=SSL4EO_STD),
    ToTensorV2()
], is_check_shapes=False)


total_size = len(input_files)
val_size = int(total_size * VAL_RATIO)
train_input = input_files[:total_size - val_size]
train_output = output_files[:total_size - val_size]
val_input = input_files[total_size - val_size:]
val_output = output_files[total_size - val_size:]

train_dataset = FireDataset(train_input, train_output, transforms=train_transforms)
val_dataset = FireDataset(val_input, val_output, transforms=val_transforms)

# persistent_workers=True keeps workers alive for multiple epochs
# pin_memory is used to transfer control of dma to gpu for data processing so cpu can busy in other things
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, prefetch_factor=1, persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=2, pin_memory=True, prefetch_factor=1, persistent_workers=True)



# here we have used Weighted focal loss because of imbalanced data in terms of fire and background pixels
# i think last it was 60:40 ratio
# focal loss is famous for handling class imbalance
# fl = -alpha * (1-pt)^gamma * log(pt) here pt is predicted probability of class and gamma is used to make number bigger if it is bigger mean large gap between truth value and predicted value
# i have not understood alpha part properly but it is used to give weight to class

class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        # we are convertin list of weights of different classes to tensor
        self.alpha = torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None
        # i have faced issue if i initialize ce loss here then during training if model and alpha are on cuda device and ce is on cpu then it will give error so i have initialized it to none and will initialize it in forward method
        self.ce = None

    def forward(self, inputs, targets):
        # it is time for forward pass and we keep everything on same device
        if self.alpha is not None and (self.ce is None or self.alpha.device != inputs.device):
            self.alpha = self.alpha.to(inputs.device)
            # cross entropy loss loss = - sum(truth_value * log(predicted_value) * weight_of_class)
            # we have not used mean because we have assigned different weight to different class 
            # it will allow to calculate loss for each pixel separately
            # the add them later after multiplying with focal part
            self.ce = nn.CrossEntropyLoss(reduction='none', weight=self.alpha)
        elif self.alpha is None and self.ce is None:
            self.ce = nn.CrossEntropyLoss(reduction='none')
        
        # we have convert targets to long because ce loss expect target in long format  and pytorch does not use 32 bit int
        targets = targets.long()
        # calculating cross entropy loss
        ce_loss = self.ce(inputs, targets)
        # calculating pt ce = -log(pt) => pt = exp(-ce)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma * ce_loss).mean()


# aplha is weight assigned to each class
# 0 index is background and 1 index is fire class
class_weights = [1.0, 2.0]
criterion = WeightedFocalLoss(alpha=class_weights, gamma=2.0)
optimizer = optim.Adam(model.parameters(), lr=LR)


mera = 0
# This is training loop for model 
for epoch in range(EPOCHS):
    # training phase
    model.train()
    total_loss = 0
    # by enumerate it will give index and data both
    for i, (images, masks) in enumerate(train_loader):
        # moving data to device and converting to float and long type
        # we have stated anything about moving of target and input to device in Dataset class beacuse it stays in cpu part
        images, masks = images.float().to(DEVICE), masks.long().to(DEVICE)
        # clear gradients for storing this fresh for current batch
        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)
        
        # backpropagation to calcuate gradients of loss w.r.t model parameters
        loss.backward()
        
        # updating model parameters using optimizer
        optimizer.step()

        total_loss += loss.item()

        # del images, masks, outputs, loss
        # if DEVICE == "cuda":
        #     torch.cuda.empty_cache()
        # gc.collect()
        
        
        print(f"Epoch {epoch+1}, Batch {i+1}, Loss: {total_loss/(i+1):.4f}")
    

    # exit training phase for this epoch and enter validation phase for this epoch
    model.eval()
    val_loss = 0
    # creating numpy array of size NUM_CLASSES x NUM_CLASSES to store confusion matrix for this epoch
    conf_mat_epoch = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    
    # disabling gradient calculation for validation phase because it is for testing purpose only we donot need to update weights here
    with torch.no_grad():

        for images, masks in val_loader:
            
            images, masks = images.float().to(DEVICE), masks.long().to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
            
            # returns the index of the max log-probability along class dimension
            preds = torch.argmax(outputs, dim=1)

            # ravel function is used to convert 2D array to 1D array because confusion matrix expect 1D array of truth value and predicted value
            # it will give count of true positive, true negative, false positive, false negative in matrix form
            # we moving data to cpu because numpy array expect data in cpu
            # we are this for each batch and adding to confusion matrix of epoch
            conf_mat_epoch += confusion_matrix(
                masks.cpu().numpy().ravel(),
                preds.cpu().numpy().ravel(),
                labels=list(range(NUM_CLASSES))
            )

            # del images, masks, outputs, preds, loss
            # if DEVICE == "cuda":
            #     torch.cuda.empty_cache()
            # gc.collect()
    #  this is for calculating iou for each class
    iou_per_class = []
    for i in range(NUM_CLASSES):
        # true positive for class i
        intersection = conf_mat_epoch[i, i]
        # conf_mat_epoch[i, :].sum() is row sum of all truly class i
        # conf_mat_epoch[:, i].sum() is col sum of all predicted as class i
        # inetersection is one actually predicted as class i and truly class i
        # intersection is to subtract because we have added it twice in row and col sum
        union = conf_mat_epoch[i, :].sum() + conf_mat_epoch[:, i].sum() - intersection
        iou = intersection / union if union > 0 else 0
        iou_per_class.append(iou)

    mean_iou = np.mean(iou_per_class)
    # accuracy = all corrected predictions / total predictions
    accuracy = np.sum(np.diag(conf_mat_epoch)) / np.sum(conf_mat_epoch)

    print("Confusion Matrix:\n", conf_mat_epoch)
    pd.DataFrame(conf_mat_epoch,
                 index=[f"True_{i}" for i in range(NUM_CLASSES)],
                 columns=[f"Pred_{i}" for i in range(NUM_CLASSES)]
                 ).to_csv(f"conf_matrix_epoch_{epoch+1}.csv")

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {total_loss/len(train_loader):.4f} "
          f"Val Loss: {val_loss/len(val_loader):.4f} "
          f"mIoU: {mean_iou:.4f} "
          f"Acc: {accuracy:.4f}")

    for cls_idx, iou_val in enumerate(iou_per_class):
        print(f"    Class {cls_idx} IoU: {iou_val:.4f}")

    df.loc[mera, 'total_loss'] = total_loss / len(train_loader)
    df.loc[mera, 'val_loss'] = val_loss / len(val_loader)
    df.loc[mera, 'miou'] = mean_iou
    df.loc[mera, 'acc'] = accuracy
    for cls_idx, iou_val in enumerate(iou_per_class):
        df.loc[mera, f'class_{cls_idx}_iou'] = iou_val
    mera += 1

    df.to_csv("metrics_progress.csv", index=False)


df.to_csv("met.csv", index=False)





