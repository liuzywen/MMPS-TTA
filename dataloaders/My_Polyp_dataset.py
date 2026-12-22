from torch.utils import data
from PIL import Image
from batchgenerators.utilities.file_and_folder_operations import *
import torchvision.transforms as transforms
from transformers import AutoTokenizer

class POLYP_dataset(data.Dataset):
    def __init__(self, root, target_test_json_path, target_size=512):
        super().__init__()
        self.root = root
        # self.domain = domain
        self.img_list = []
        self.label_list = []
        self.text_list = []
        for domain in target_test_json_path.keys():
            json_list = target_test_json_path[domain]
            for json_path in json_list:
                if os.path.exists(json_path):
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    for sample in data:
                        self.img_list.append(os.path.join(self.root, domain, "images", sample["img_name"]))
                        self.label_list.append(os.path.join(self.root, domain, "masks",sample.get("mask_name", sample["img_name"])))  # 使用 get 避免 KeyError
                        self.text_list.append(sample["prompts"]["p6"])

        self.tokenizer = AutoTokenizer.from_pretrained(r"H:\zjn\model\cxr-bert1", trust_remote_code=True)
        self.target_size = (target_size, target_size)
        # self.img_list = self.img_list[:200]
        # self.label_list = self.label_list[:200]
        # self.text_list = self.text_list[:200]
        self.len = len(self.img_list)

        self.img_transform = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor()])

    def __len__(self):
        return self.len

    def __getitem__(self, item):
        img_file = self.img_list[item]
        label_file = self.label_list[item]
        text = self.text_list[item]
        img = Image.open(img_file).convert('RGB')
        label = Image.open(label_file).convert('L')

        img = self.img_transform(img)
        label = self.gt_transform(label)

        token_output = self.tokenizer.encode_plus(text, padding='max_length',
                                                  max_length=24,
                                                  truncation=True,
                                                  return_attention_mask=True,
                                                  return_tensors='pt')
        token, mask = token_output['input_ids'], token_output['attention_mask']
        text = {'input_ids': token.squeeze(dim=0).cuda().long(), 'attention_mask': mask.squeeze(dim=0).cuda().long()}

        return img, label, img_file, text

# class POLYP_dataset(data.Dataset):
#     def __init__(self, root, img_list, label_list, target_size=512):
#         super().__init__()
#         self.root = root
#         self.img_list = img_list
#         self.label_list = label_list
#         self.len = len(img_list)
#         self.target_size = (target_size, target_size)
#
#         self.img_transform = transforms.Compose([
#             transforms.Resize(self.target_size),
#             transforms.ToTensor(),
#             transforms.Normalize([0.485, 0.456, 0.406],
#                                  [0.229, 0.224, 0.225])])
#         self.gt_transform = transforms.Compose([
#             transforms.Resize(self.target_size),
#             transforms.ToTensor()])
#
#     def __len__(self):
#         return self.len
#
#     def __getitem__(self, item):
#         img_file = os.path.join(self.root, self.img_list[item])
#         label_file = os.path.join(self.root, self.label_list[item])
#         img = Image.open(img_file).convert('RGB')
#         label = Image.open(label_file).convert('L')
#
#         img = self.img_transform(img)
#         label = self.gt_transform(label)
#
#         return img, label, img_file
