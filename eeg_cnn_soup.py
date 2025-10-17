
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

# -------------------------
# Config (paper settings)
# -------------------------
IMAGE_SIZES = [112, 168, 224, 280, 336, 392, 448]  # paper: 7 sizes
FINAL_EVAL_SIZE = 224  # paper says scalogram resolution 224x224 performs best
EPOCHS = 15
BATCH_SIZE = 6
LR = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT_P = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3

# Paths -- update for your files
csv_file = "labeledimagesspectrograms100.csv"  # your CSV
root_image_folder = "."  # replace with folder that contains the images subfolders or images
OUTPUT_DIR = "checkpoints_soup"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# Dataset (CSV with filename, label) -- label in {-1,0,1}? paper labels -1,0,+1; your csv previously shifted +1
# We'll map labels to {0,1,2}
# -------------------------
class CSVImageDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        df = pd.read_csv(csv_file)
        # assume df columns: filename, label (if not, adapt)
        if df.shape[1] >= 2:
            self.fnames = df.iloc[:, 0].astype(str).tolist()
            raw_labels = df.iloc[:, 1].tolist()
        else:
            raise ValueError("CSV must have at least 2 columns: filename, label")
        # map labels to 0/1/2
        self.labels = [int(l) + 1 if int(l) in [-1,0,1] else int(l) for l in raw_labels]  # matches your previous +1 shift
        self.root = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.fnames[idx])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# -------------------------
# EEG-CNN model matching Table 2 (lightweight)
# We implement 6 conv blocks with channels: 16,32,64,128,256,512, then adaptive pool -> FCs
# -------------------------
class EEG_CNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES, dropout_p=DROPOUT_P):
        super().__init__()
        chans = [16, 32, 64, 128, 256, 512]
        layers = []
        prev = in_channels
        for out in chans:
            layers += [
                nn.Conv2d(prev, out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2)  # halves spatial dims
            ]
            prev = out
        self.features = nn.Sequential(*layers)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1,1))  # to get (512,1,1) as in Table 2 final conv
        self.dropout = nn.Dropout(dropout_p)
        self.fc1 = nn.Linear(512, 512)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# -------------------------
# Utility: train / validate loops
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        # L2 included via optimizer weight_decay; don't add manually
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    preds_all = []
    labels_all = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    avg_loss = running_loss / total
    prec = precision_score(labels_all, preds_all, average='weighted', zero_division=0)
    rec = recall_score(labels_all, preds_all, average='weighted', zero_division=0)
    f1 = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
    cm = confusion_matrix(labels_all, preds_all)
    return avg_loss, acc, (prec, rec, f1), cm

# -------------------------
# Main training across image sizes
# -------------------------
def run_training_for_size(img_size, dataset, seed=42):
    # transforms as paper: augmentation + normalization
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10),  # rotation -10..10
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    # Create dataset with given transforms by wrapping indices; to avoid re-reading CSV, reuse dataset but apply transform inside a lightweight wrapper
    base_df = pd.read_csv(csv_file)
    all_indices = np.arange(len(base_df))
    labels = (base_df.iloc[:,1].astype(int) + 1).values  # ensure 0/1/2
    # stratified split into train (80), val (10), test (10)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, temp_idx = next(sss1.split(all_indices, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(sss2.split(temp_idx, labels[temp_idx]))

    # Datasets that re-open image with new transform
    class WrappedDataset(Dataset):
        def __init__(self, df, indices, root, transform):
            self.df = df
            self.idx = indices
            self.root = root
            self.transform = transform
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            row = self.df.iloc[self.idx[i]]
            img = Image.open(os.path.join(self.root, str(row.iloc[0]))).convert("RGB")
            label = int(row.iloc[1]) + 1
            if self.transform: img = self.transform(img)
            return img, label

    train_ds = WrappedDataset(base_df, train_idx, root_image_folder, train_transform)
    val_ds = WrappedDataset(base_df, val_idx, root_image_folder, test_transform)
    test_ds = WrappedDataset(base_df, test_idx, root_image_folder, test_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = EEG_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    history = {"train_loss":[], "train_acc":[], "val_loss":[], "val_acc":[]}
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"[size {img_size}] Epoch {epoch+1}/{EPOCHS}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f"eeg_cnn_{img_size}.pth"))
    # also evaluate on test set (final)
    test_loss, test_acc, (prec,rec,f1), cm = evaluate(model, test_loader, criterion)
    print(f"[size {img_size}] TEST acc={test_acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")
    return os.path.join(OUTPUT_DIR, f"eeg_cnn_{img_size}.pth"), history, (test_loss, test_acc, prec, rec, f1, cm)

# -------------------------
# Weight averaging (uniform soup)
# -------------------------
def build_uniform_soup(checkpoint_paths):
    assert len(checkpoint_paths) > 0
    # load first as template
    state_dicts = [torch.load(p, map_location='cpu') for p in checkpoint_paths]
    # create averaged state dict
    avg_state = {}
    for k in state_dicts[0].keys():
        # skip optimizer keys (none present) and buffers that may be ints etc - but averaging tensors only
        vals = [sd[k].float() for sd in state_dicts]  # cast to float for safety
        stacked = torch.stack(vals, dim=0)
        avg = torch.mean(stacked, dim=0)
        avg_state[k] = avg
    # save averaged dict
    avg_path = os.path.join(OUTPUT_DIR, "eeg_cnn_soup_uniform.pth")
    torch.save(avg_state, avg_path)
    print("Saved uniform soup at:", avg_path)
    return avg_path

# -------------------------
# Grad-CAM helper (simple)
# -------------------------
def grad_cam(model, image_tensor, target_class=None, target_layer=None):
    # simple Grad-CAM using gradients hooking on last conv (the last layer of self.features)
    model.eval()
    if target_layer is None:
        # choose last conv layer
        target_layer = model.features[-3]  # because pattern: Conv,BN,ReLU,MaxPool -> last conv likely at -4; adjust if necessary
    activations = {}
    grads = {}
    def forward_hook(module, input, output):
        activations['val'] = output.detach()
    def backward_hook(module, grad_in, grad_out):
        grads['val'] = grad_out[0].detach()

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_backward_hook(backward_hook)

    image = image_tensor.unsqueeze(0).to(DEVICE)  # (1,C,H,W)
    image.requires_grad = True
    outputs = model(image)
    if target_class is None:
        target_class = outputs.argmax(dim=1).item()
    score = outputs[0, target_class]
    model.zero_grad()
    score.backward(retain_graph=True)

    activ = activations['val'][0]   # (C, H, W)
    grad = grads['val'][0]         # (C, H, W)
    weights = torch.mean(grad, dim=(1,2))  # (C,)
    cam = torch.zeros(activ.shape[1:], dtype=torch.float32).to(DEVICE)
    for i, w in enumerate(weights):
        cam += w * activ[i]
    cam = torch.relu(cam)
    cam = cam.cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    # cleanup
    handle_f.remove()
    handle_b.remove()
    return cam, target_class

# -------------------------
# Orchestrate: train all sizes, build soup, evaluate
# -------------------------
if __name__ == "__main__":
    # sanity check CSV exist
    assert os.path.exists(csv_file), f"CSV file not found: {csv_file}"
    # Train all models for each size and save best checkpoints
    saved_paths = []
    summaries = {}
    for s in IMAGE_SIZES:
        path, hist, test_stats = run_training_for_size(s, None)
        saved_paths.append(path)
        summaries[s] = (hist, test_stats)
    # Build uniform soup
    soup_path = build_uniform_soup(saved_paths)

    # Load soup into EEG_CNN and evaluate on FINAL_EVAL_SIZE test split
    model_soup = EEG_CNN().to(DEVICE)
    avg_state = torch.load(soup_path, map_location=DEVICE)
    model_soup.load_state_dict(avg_state)
    # Build test loader with FINAL_EVAL_SIZE
    # Using same splitting approach used in run_training_for_size to build test loader
    base_df = pd.read_csv(csv_file)
    all_indices = np.arange(len(base_df))
    labels = (base_df.iloc[:,1].astype(int) + 1).values
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, temp_idx = next(sss1.split(all_indices, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    val_idx, test_idx = next(sss2.split(temp_idx, labels))
    # test dataset transforms
    test_transform = transforms.Compose([
        transforms.Resize((FINAL_EVAL_SIZE, FINAL_EVAL_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    class SimpleWrapped(Dataset):
        def __init__(self, df, idxs, root, transform):
            self.df = df
            self.idxs = idxs
            self.root = root
            self.transform = transform
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i):
            row = self.df.iloc[self.idxs[i]]
            img = Image.open(os.path.join(self.root, str(row.iloc[0]))).convert("RGB")
            label = int(row.iloc[1]) + 1
            if self.transform: img = self.transform(img)
            return img, label
    test_ds = SimpleWrapped(base_df, test_idx, root_image_folder, test_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, (prec,rec,f1), cm = evaluate(model_soup, test_loader, criterion)
    print("Soup Test Acc:", test_acc, "Prec:", prec, "Rec:", rec, "F1:", f1)
    print("Confusion matrix:\n", cm)

    # Grad-CAM sample on first test image
    sample_img, sample_label = test_ds[0]
    cam_map, pred_class = grad_cam(model_soup, sample_img, target_class=None)
    # plot overlay
    import matplotlib.cm as cmplt
    plt.imshow(transforms.ToPILImage()( (sample_img * torch.tensor([0.229,0.224,0.225])[:,None,None]) + torch.tensor([0.485,0.456,0.406])[:,None,None] ))
    plt.imshow(cam_map, cmap='jet', alpha=0.5, extent=(0, sample_img.shape[2], sample_img.shape[1], 0))
    plt.title(f"Grad-CAM Pred:{pred_class} True:{sample_label}")
    plt.axis('off')
    plt.show()
