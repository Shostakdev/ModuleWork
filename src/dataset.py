import os
import json
import kaggle
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from src import config


def download_dataset():
    """Configures API and downloads dataset."""
    # 1. Setup Kaggle Config
    kaggle_dir = os.path.expanduser('~/.kaggle')
    os.makedirs(kaggle_dir, exist_ok=True)
    config_path = os.path.join(kaggle_dir, 'kaggle.json')

    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            json.dump({"username": config.KAGGLE_USERNAME, "key": config.KAGGLE_KEY}, f)

    # 2. Download
    dataset_name = "puneet6060/intel-image-classification"

    # Check if exists
    if os.path.exists(os.path.join(config.DATA_DIR, 'seg_train')):
        print("[INFO] Dataset already exists. Skipping download.")
        return

    print(f"[INFO] Downloading dataset: {dataset_name}...")
    try:
        kaggle.api.dataset_download_files(dataset_name, path=config.DATA_DIR, unzip=True)
        print("[INFO] Download and extraction successful.")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")


def get_dataloaders(augment=False):
    """
    Creates DataLoaders for Train, Val, and Test.
    augment (bool): If True, applies advanced augmentations to training set.
    """
    # 1. Define Transforms
    if augment:
        train_tfm = transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    else:
        train_tfm = transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    test_tfm = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 2. Define Paths
    train_dir = os.path.join(config.DATA_DIR, 'seg_train', 'seg_train')
    test_dir = os.path.join(config.DATA_DIR, 'seg_test', 'seg_test')

    # Fallback for folder structure
    if not os.path.exists(train_dir):
        train_dir = os.path.join(config.DATA_DIR, 'seg_train')
        test_dir = os.path.join(config.DATA_DIR, 'seg_test')

    # 3. Create Datasets
    full_train = datasets.ImageFolder(train_dir, transform=train_tfm)
    test_ds = datasets.ImageFolder(test_dir, transform=test_tfm)

    # 4. Validation Split (80/20)
    train_size = int(0.8 * len(full_train))
    val_size = len(full_train) - train_size
    train_ds, val_ds = random_split(full_train, [train_size, val_size])

    # 5. DataLoaders
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

    return train_loader, val_loader, test_loader, full_train.classes