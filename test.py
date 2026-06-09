import os
import warnings
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import train

warnings.filterwarnings('ignore')

device = train.device

def visualize_prediction(image, true_mask, pred_mask, class_rgb_values, class_names):
    image_np = image.cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_np = std * image_np + mean
    image_np = np.clip(image_np, 0, 1)

    true_mask_np = true_mask.cpu().numpy()
    pred_mask_np = pred_mask.cpu().numpy()

    true_mask_rgb = train.map_mask_to_rgb(true_mask_np, class_rgb_values)
    pred_mask_rgb = train.map_mask_to_rgb(pred_mask_np, class_rgb_values)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image_np)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(true_mask_rgb)
    axes[1].set_title('Ground Truth Mask')
    axes[1].axis('off')

    axes[2].imshow(pred_mask_rgb)
    axes[2].set_title('Predicted Mask')
    axes[2].axis('off')

    fig.tight_layout()
    plt.show()

def get_simple_test_loader(img_dir, msk_dir, transform, start, end, batch_size):
    dataset = train.OffRoadDataset(
        image_dir=img_dir,
        mask_dir=msk_dir,
        class_rgb_values=train.CLASS_RGB_VALUES,
        start_idx=start,
        end_idx=end
    )
    
    class TestSubset(torch.utils.data.Dataset):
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
            
    return DataLoader(TestSubset(dataset, transform), batch_size=batch_size, num_workers=2)

def run_test_evaluation(model, test_loader, criterion, metrics, device):
    model.eval()
    running_loss = 0.0
    metrics.reset()

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            running_loss += loss.item() * images.size(0)
            metrics.update(outputs, masks)
            
            # Visualize the first batch
            if batch_idx == 0:
                preds_idx = torch.argmax(outputs, dim=1)
                for i in range(min(4, images.size(0))):
                    visualize_prediction(images[i], masks[i], preds_idx[i], train.CLASS_RGB_VALUES, train.CLASS_NAMES)

    test_loss = running_loss / len(test_loader.dataset)
    test_metrics = metrics.compute()
    print(f'Test Loss: {test_loss:.4f} | IoU: {test_metrics["iou"]:.4f} | F1: {test_metrics["f1"]:.4f} | Acc: {test_metrics["accuracy"]:.4f}')

def main():
    # 1. Extract the test dataset
    test_zip_path = '/content/drive/MyDrive/Offroad_Segmentation_testImages.zip'
    test_extract_path = './Offroad_Test_Dataset'

    if os.path.exists(test_zip_path):
        with zipfile.ZipFile(test_zip_path, 'r') as zip_ref:
            zip_ref.extractall(test_extract_path)
        print(f'Extracted {test_zip_path} to {test_extract_path}')
    else:
        print(f'Warning: {test_zip_path} not found. Using training dataset paths.')
        test_extract_path = train.ROOT_DIR

    # 2. Identify Test Folders
    # The structure usually has images and masks inside subfolders
    TEST_IMAGE_DIR = os.path.join(test_extract_path, 'images') if os.path.exists(os.path.join(test_extract_path, 'images')) else train.IMAGE_DIR
    TEST_MASK_DIR = os.path.join(test_extract_path, 'masks') if os.path.exists(os.path.join(test_extract_path, 'masks')) else train.MASK_DIR

    # 4. Execute Evaluation
    START_IDX = 11
    END_IDX = 15
    BATCH_SIZE = 2

    test_loader = get_simple_test_loader(TEST_IMAGE_DIR, TEST_MASK_DIR, train.val_transform, START_IDX, END_IDX, BATCH_SIZE)

    model = train.build_model(num_classes=len(train.CLASS_NAMES)).to(device)
    
    if os.path.exists('unet_model.pth'):
        model.load_state_dict(torch.load('unet_model.pth', map_location=device))
        print('Loaded model weights from unet_model.pth')
    else:
        print('Warning: unet_model.pth not found. Playing with untrained random weights.')
        
    test_criterion = train.CombinedLoss(weight_ce=0.5, weight_dice=0.5, ignore_index=-100)
    test_metrics = train.SegMetrics(num_classes=len(train.CLASS_NAMES), ignore_index=None)

    run_test_evaluation(model, test_loader, test_criterion, test_metrics, device)

if __name__ == '__main__':
    main()
