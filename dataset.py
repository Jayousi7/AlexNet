import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader


class FancyPCA(object):
    """
    Exact implementation of the RGB PCA-based data augmentation
    described in Section 4.1 of the AlexNet paper.
    """

    def __init__(self, alpha_std=0.1):
        self.alpha_std = alpha_std
        # Standard eigenvalues and eigenvectors
        self.eigvals = torch.tensor([0.2175, 0.0188, 0.0045])
        self.eigvecs = torch.tensor([
            [-0.5675, 0.7192, 0.4009],
            [-0.5808, -0.0045, -0.8140],
            [-0.5836, -0.6948, 0.4203]
        ])

    def __call__(self, tensor):
        alpha = torch.normal(mean=0.0, std=self.alpha_std, size=(3,))
        rgb_offset = torch.matmul(self.eigvecs, self.eigvals * alpha)
        rgb_offset = rgb_offset.view(3, 1, 1)
        return tensor + rgb_offset


class StackTenCrop:
    def __init__(self):
        #standard CIFAR-100 normalization values
        self.normalize = transforms.Normalize(mean=[0.5071, 0.4865, 0.4409],
                                              std=[0.2673, 0.2564, 0.2762])
        self.to_tensor = transforms.ToTensor()

    def __call__(self, crops):
        return torch.stack([self.normalize(self.to_tensor(crop)) for crop in crops])


def get_cifar100_dataloaders(data_dir, batch_size_train=128, batch_size_test=32, num_workers=6):
    # CIFAR-100 normalization values
    normalize = transforms.Normalize(mean=[0.5071, 0.4865, 0.4409],
                                     std=[0.2673, 0.2564, 0.2762])

    train_transforms = transforms.Compose([
        transforms.Resize(36),  # Upscales the 32x32 CIFAR image
        transforms.RandomCrop(32),  # Crops it so AlexNet doesn't crash
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        FancyPCA(alpha_std=0.1),
        normalize
    ])

    test_transforms = transforms.Compose([
        transforms.Resize(36),  # Upscales the 32x32 CIFAR image
        transforms.TenCrop(32),
        StackTenCrop()
    ])

    print("Downloading and loading CIFAR-100 dataset...")

    # CIFAR-100 Training Set (Auto-downloads if missing)
    train_dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transforms
    )

    # CIFAR-100 Testing Set (Auto-downloads if missing)
    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transforms
    )

    # We can safely turn shuffle back to True because we are no longer streaming!
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print("CIFAR-100 dataset loaded successfully.")
    return train_loader, test_loader