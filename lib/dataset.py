import torch
from torch.utils.data import Dataset
from torchvision import transforms
import os
from PIL import Image

class ImageDataset(Dataset):
    def __init__(self, path, size=512, transform=None, is_text=False, image_types=None):
        super().__init__()
        self.path = path
        if image_types is None:
            self.image_types = ['.png', '.jpg', '.jpeg', '.bmp', '.gif']
        else:
            self.image_types = [ext.lower() for ext in image_types]

        self.image_path_list = []
        for file in os.listdir(path):
            file_path = os.path.join(path, file)
            ext = os.path.splitext(file_path)[1].lower()
            if os.path.isfile(file_path) and ext in self.image_types:
                self.image_path_list.append(file_path)

        self.num = len(self.image_path_list)

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(size),
                transforms.ToTensor()
            ])
        else:
            self.transform = transform

        self.is_text = is_text
    def __len__(self):
        return self.num

    def __getitem__(self, item):
        image_path = self.image_path_list[item % self.num]
        image = Image.open(image_path)
        image = self.transform(image)
        batch = {}
        batch['image'] = image
        batch['image_path'] = image_path
        # caption_path = os.path.splitext(image_path)[0] + ".txt"
        # if os.path.exists(caption_path):
        #     with open(caption_path, "r", encoding="utf-8") as f:
        #         caption = f.read().strip()
        #     batch['caption'] = caption
        # else:
        #     batch['caption'] = ""
        if self.is_text:
            root = os.path.splitext(image_path)[0]
            txt_path = f"{root}.txt"
            with open(txt_path, "r") as f:
                text = f.read()
            batch['text'] = text
        return batch


