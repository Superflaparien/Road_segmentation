import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import f1_score
from PIL import Image
import os
import numpy as np
from data.mask_to_submission import masks_to_submission




class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        
        # Decoder
        self.dec4 = self.upconv_block(1024, 512)
        self.dec3 = self.upconv_block(512, 256)
        self.dec2 = self.upconv_block(256, 128)
        self.dec1 = self.upconv_block(128, 64)
        
        # Final Output
        self.final = nn.Conv2d(64, 1, kernel_size=1)
    
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            self.conv_block(out_channels, out_channels)
        )
    
    def forward(self, x):
        # Encoder path
        enc1 = self.enc1(x)
        enc2 = self.enc2(F.max_pool2d(enc1, 2))
        enc3 = self.enc3(F.max_pool2d(enc2, 2))
        enc4 = self.enc4(F.max_pool2d(enc3, 2))
        
        # Bottleneck
        bottleneck = self.bottleneck(F.max_pool2d(enc4, 2))
        
        # Decoder path
        dec4 = self.dec4(bottleneck) + enc4
        dec3 = self.dec3(dec4) + enc3
        dec2 = self.dec2(dec3) + enc2
        dec1 = self.dec1(dec2) + enc1
        
        # Final output
        return torch.sigmoid(self.final(dec1))




#=-=-=-=- DATALOADER -=-=-=-=-=-=-=-=-=-=-=-=-=

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        
        # Get sorted list of files to ensure alignment
        self.image_filenames = sorted(os.listdir(images_dir))
        self.mask_filenames = sorted(os.listdir(masks_dir))
    
    def __len__(self):
        return len(self.image_filenames)
    
    def __getitem__(self, idx):
        # Load image and mask
        image_path = os.path.join(self.images_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.masks_dir, self.mask_filenames[idx])
        
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Grayscale
        
        if self.transform:
            # Apply transformations to both image and mask
            image = self.transform(image)
            mask = self.transform(mask)
        
        # Ensure mask is binary
        mask = (mask > 0.5).float()
        
        return image, mask


class F1Loss(nn.Module):
    def __init__(self, epsilon=1e-7):
        super(F1Loss, self).__init__()
        self.epsilon = epsilon  # Small value to avoid division by zero
    
    def forward(self, preds, targets):
        # Flatten tensors
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        # Compute TP, FP, FN
        tp = (preds * targets).sum()  # True positives
        fp = ((1 - targets) * preds).sum()  # False positives
        fn = (targets * (1 - preds)).sum()  # False negatives
        
        # Compute F1 score components
        precision = tp / (tp + fp + self.epsilon)
        recall = tp / (tp + fn + self.epsilon)
        f1 = 2 * (precision * recall) / (precision + recall + self.epsilon)
        
        # Return 1 - F1 score to minimize
        return 1 - f1

print("LOADED")

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
model_path = os.path.join(os.path.dirname(__file__), "unet_model_BCE-DICE_precise_flips_300_bestF1.pth")
model.load_state_dict(torch.load(model_path, map_location=device))
#model.load_state_dict(torch.load("C:\\Users\\mathi\\Downloads\\Road_finding\\unet_model_BCE-DICE_precise_flips_1000_bestF1.pth", map_location=device))
model.eval()

# Define the transformation for input images
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # Ensure consistency with training
])

# Test image directory
#test_dir = "C:\\Users\\mathi\\Downloads\\Road_finding\\data\\test_set_images"
test_dir = os.path.join(os.path.dirname(__file__), "test_set_images")

output_dir = "predicted_masks"  # Directory to save masks
os.makedirs(output_dir, exist_ok=True)

# Process each test image
def numeric_sort_key(name):
    # Extract the numeric part of the name and convert to an integer
    return int(name.split('_')[-1])

for folder_name in sorted(os.listdir(test_dir), key=numeric_sort_key):
    folder_path = os.path.join(test_dir, folder_name)
    if os.path.isdir(folder_path):
        for file_name in sorted(os.listdir(folder_path)):
            file_path = os.path.join(folder_path, file_name)
            print(f"Processing {file_path}")

            # Load and preprocess the test image
            image = Image.open(file_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0).to(device)

            # Generate prediction
            with torch.no_grad():
                prediction = model(image_tensor)
            
            # Convert prediction to binary mask
            prediction_np = (prediction.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255

            # Save the binary mask
            output_filename = os.path.join(output_dir, f"{folder_name}_{file_name}")
            Image.fromarray(prediction_np).save(output_filename)

# Generate submission.csv using masks_to_submission.py
mask_files = sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir)])
submission_filename = "submission.csv"
masks_to_submission(submission_filename, *mask_files)
print(f"Submission file created: {submission_filename}")
