import os
import random
import warnings

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.optim as optim
import torchmetrics
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CLASS_NAMES = [
    'background', 'road', 'marking', 'curb', 'obstacle', 'person',
    'car', 'truck', 'bus', 'caravan', 'trailer', 'train', 'motorcycle',
    'bicycle', 'sky', 'building', 'wall', 'fence', 'guard_rail', 'bridge',
    'tunnel', 'pole', 'polegroup', 'traffic_light', 'traffic_sign',
    'vegetation', 'terrain', 'rock', 'water', 'road_line', 'traffic_cone',
    'dynamic', 'static', 'ground', 'sidewalk', 'parking_slot', 'rail_track'
]

CLASS_RGB_VALUES = [
    [0, 0, 0], [128, 64, 128], [250, 170, 160], [244, 35, 232],
    [220, 20, 60], [220, 20, 60], [0, 0, 142], [0, 0, 70],
    [0, 60, 100], [0, 0, 90], [0, 0, 110], [0, 80, 100],
    [0, 0, 230], [119, 11, 32], [70, 130, 180], [70, 70, 70],
    [102, 102, 156], [190, 153, 153], [180, 165, 180], [150, 100, 100],
    [150, 120, 90], [153, 153, 153], [153, 153, 153], [250, 170, 30],
    [220, 220, 0], [107, 142, 35], [152, 251, 152], [100, 100, 100],
    [0, 130, 180], [250, 170, 160], [255, 0, 0], [111, 74, 0],
    [81, 0, 81], [230, 150, 140], [100, 80, 0], [180, 150, 100],
    [130, 100, 100]
]

class_to_idx = {cls_name: i for i, cls_name in enumerate(CLASS_NAMES)}
idx_to_class = {i: cls_name for i, cls_name in enumerate(CLASS_NAMES)}

def map_mask_to_class_idx(mask, class_rgb_values):
    width, height, _ = mask.shape
    segmentation_mask = np.zeros((width, height), dtype=np.int64)
    for i, rgb in enumerate(class_rgb_values):
        segmentation_mask[(mask == rgb).all(axis=-1)] = i
    return segmentation_mask

def map_mask_to_rgb(mask_idx, class_rgb_values):
    width, height = mask_idx.shape
    rgb_mask = np.zeros((width, height, 3), dtype=np.uint8)
    for i, rgb in enumerate(class_rgb_values):
        rgb_mask[mask_idx == i] = rgb
    return rgb_mask

ROOT_DIR = 'Offroad_Segmentation_Training_Dataset'
IMAGE_DIR = os.path.join(ROOT_DIR, 'train', 'Color_Images')
MASK_DIR = os.path.join(ROOT_DIR, 'train', 'Segmentation')
TRAIN_VAL_TEST_SPLIT = {'train': 0.7, 'val': 0.15, 'test': 0.15}
SEED = 42

IMG_HEIGHT = 256
IMG_WIDTH = 256

train_transform = A.Compose([
    A.Resize(IMG_HEIGHT, IMG_WIDTH),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(IMG_HEIGHT, IMG_WIDTH),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

class OffRoadDataset(Dataset):
    def __init__(self, image_dir, mask_dir, class_rgb_values, transform=None, start_idx=None, end_idx=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.class_rgb_values = class_rgb_values

        all_image_filenames = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        all_mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith('.png')])

        image_map = {os.path.splitext(f)[0]: f for f in all_image_filenames}
        mask_map = {os.path.splitext(f)[0]: f for f in all_mask_filenames}

        common_bases = sorted(list(set(image_map.keys()).intersection(set(mask_map.keys()))))

        if start_idx is not None or end_idx is not None:
            s = start_idx if start_idx is not None else 0
            e = end_idx if end_idx is not None else len(common_bases)
            common_bases = common_bases[s:e]

        self.image_filenames = [image_map[b] for b in common_bases]
        self.mask_filenames = [mask_map[b] for b in common_bases]

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_filenames[idx])

        image = np.array(Image.open(img_path).convert('RGB'))
        mask = np.array(Image.open(mask_path).convert('RGB'))

        mask = map_mask_to_class_idx(mask, self.class_rgb_values)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']

        return image, mask

def build_dataloaders(image_dir, mask_dir, class_rgb_values, train_transform, val_transform, train_val_test_split, seed, batch_size=16, num_workers=2, start_idx=None, end_idx=None):
    full_dataset = OffRoadDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        class_rgb_values=class_rgb_values,
        start_idx=start_idx,
        end_idx=end_idx
    )

    total_size = len(full_dataset)
    train_size = int(train_val_test_split['train'] * total_size)
    val_size = int(train_val_test_split['val'] * total_size)
    test_size = total_size - train_size - val_size

    train_raw, val_raw, test_raw = random_split(full_dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(seed))

    class TransformedDataset(Dataset):
        def __init__(self, ds, tf): 
            self.ds = ds
            self.tf = tf
        def __len__(self): 
            return len(self.ds)
        def __getitem__(self, i):
            img, msk = self.ds[i]
            if self.tf: 
                res = self.tf(image=img, mask=msk)
                img, msk = res['image'], res['mask']
            return img, msk.long()

    return (DataLoader(TransformedDataset(train_raw, train_transform), batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(TransformedDataset(val_raw, val_transform), batch_size=batch_size, num_workers=num_workers),
            DataLoader(TransformedDataset(test_raw, val_transform), batch_size=batch_size, num_workers=num_workers))

def build_model(encoder_name='efficientnet-b0', encoder_weights='imagenet', num_classes=len(CLASS_NAMES)):
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=None,
    )
    return model

class CombinedLoss(nn.Module):
    def __init__(self, weight_ce=0.5, weight_dice=0.5, ignore_index=None):
        super(CombinedLoss, self).__init__()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.ignore_index = ignore_index
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index if ignore_index is not None else -100)
        self.dice_loss = smp.losses.DiceLoss(mode='multiclass', ignore_index=ignore_index)

    def forward(self, y_pr, y_gt):
        ce = self.ce_loss(y_pr, y_gt)
        dice = self.dice_loss(y_pr, y_gt)
        return self.weight_ce * ce + self.weight_dice * dice

class SegMetrics:
    def __init__(self, num_classes, ignore_index=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        self.metrics = {
            'iou': torchmetrics.classification.MulticlassJaccardIndex(
                num_classes=num_classes,
                ignore_index=ignore_index
            ),
            'f1': torchmetrics.classification.MulticlassF1Score(
                num_classes=num_classes,
                ignore_index=ignore_index,
                average='macro'
            ),
            'accuracy': torchmetrics.classification.MulticlassAccuracy(
                num_classes=num_classes,
                ignore_index=ignore_index,
                average='micro'
            )
        }

    def update(self, preds, target):
        preds_idx = torch.argmax(preds, dim=1)
        for metric_fn in self.metrics.values():
            metric_fn.update(preds_idx.cpu(), target.cpu())

    def compute(self):
        results = {}
        for metric_name, metric_fn in self.metrics.items():
            results[metric_name] = metric_fn.compute().item()
        return results

    def reset(self):
        for metric_fn in self.metrics.values():
            metric_fn.reset()

def train_one_epoch(model, dataloader, criterion, optimizer, metrics, device, epoch):
    model.train()
    running_loss = 0.0
    metrics.reset()

    for batch_idx, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        metrics.update(outputs, masks)

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_metrics = metrics.compute()
    print(f'Epoch {epoch+1} Train Loss: {epoch_loss:.4f} | IoU: {epoch_metrics["iou"]:.4f} | F1: {epoch_metrics["f1"]:.4f} | Acc: {epoch_metrics["accuracy"]:.4f}')

    return epoch_loss, epoch_metrics

def validate(model, dataloader, criterion, metrics, device, epoch):
    model.eval()
    running_loss = 0.0
    metrics.reset()

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            running_loss += loss.item() * images.size(0)
            metrics.update(outputs, masks)

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_metrics = metrics.compute()
    print(f'Epoch {epoch+1} Val Loss: {epoch_loss:.4f} | IoU: {epoch_metrics["iou"]:.4f} | F1: {epoch_metrics["f1"]:.4f} | Acc: {epoch_metrics["accuracy"]:.4f}')

    return epoch_loss, epoch_metrics

def run_training(model, train_loader, val_loader, criterion, optimizer, metrics, device, num_epochs):
    train_losses = []
    val_losses = []
    train_metrics = {'iou': [], 'f1': [], 'accuracy': []}
    val_metrics = {'iou': [], 'f1': [], 'accuracy': []}

    for epoch in range(num_epochs):
        print(f'\n--- Epoch {epoch+1}/{num_epochs} ---')
        epoch_train_loss, epoch_train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, metrics, device, epoch)
        train_losses.append(epoch_train_loss)
        for key in train_metrics: 
            train_metrics[key].append(epoch_train_metrics[key])

        epoch_val_loss, epoch_val_metrics = validate(model, val_loader, criterion, metrics, device, epoch)
        val_losses.append(epoch_val_loss)
        for key in val_metrics: 
            val_metrics[key].append(epoch_val_metrics[key])

    print('\nTraining complete.')
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics
    }

def main():
    START_IDX = 57
    END_IDX = 84
    BATCH_SIZE = 4
    NUM_EPOCHS = 4

    train_loader, val_loader, test_loader = build_dataloaders(
        image_dir=IMAGE_DIR,
        mask_dir=MASK_DIR,
        class_rgb_values=CLASS_RGB_VALUES,
        train_transform=train_transform,
        val_transform=val_transform,
        train_val_test_split=TRAIN_VAL_TEST_SPLIT,
        seed=SEED,
        batch_size=BATCH_SIZE,
        num_workers=2,
        start_idx=START_IDX,
        end_idx=END_IDX
    )

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    criterion = CombinedLoss(weight_ce=0.5, weight_dice=0.5, ignore_index=-100)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    metrics = SegMetrics(num_classes=len(CLASS_NAMES), ignore_index=None)

    training_history = run_training(model, train_loader, val_loader, criterion, optimizer, metrics, device, num_epochs=NUM_EPOCHS)
    
    torch.save(model.state_dict(), 'unet_model.pth')
    print('Model saved to unet_model.pth')

if __name__ == '__main__':
    main()
