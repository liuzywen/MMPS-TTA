import re
from collections import defaultdict
import os
import json
import torch

def parse_description_strict(desc):
    """
    严格按顺序解析描述：
    one small green square polyp, ...
    """
    desc = desc.lower().strip()
    # 取逗号前的部分
    first_part = desc.split(",")[0]
    tokens = first_part.split()

    found = {"count": None, "size": None, "color": None, "shape": None}

    if len(tokens) >= 1:
        found["count"] = tokens[0]
    if len(tokens) >= 2:
        found["size"] = tokens[1]
    if len(tokens) >= 3:
        found["color"] = tokens[2]
    if len(tokens) >= 4:    # ['a', 'an', 'bottom', 'center', 'circle', 'ear', 'end', 'flat', 'heart', 'hexagon', 'it', 'kidney', 'large', 'middle', 'mouth',
                            # 'octagon', 'ossification', 'oval', 'ovoid',
                            # 'rectangle', 'rectangular', 'right', 'round', 'semicircle', 'square', 'stomach', 'teardrop', 'teat', 'thumb', 'triangle', 'triangular']
        found["shape"] = tokens[3]

    return found


def analyze_descriptions_strict(text_list):
    categories = defaultdict(set)
    for line in text_list:
        result = parse_description_strict(line)
        for cat, val in result.items():
            if val is not None:
                categories[cat].add(val)

    print("统计结果：")
    for cat, vals in categories.items():
        print(f"{cat}: {sorted(list(vals))}")

text_list = []
original = ['BKAI', 'CVC-ClinicDB', 'ETIS-LaribPolypDB', 'Kvasir-SEG']
for domain in original:
    for split in ["train", "test", "val"]:
        json_path = os.path.join(r"H:\zjn\dataset\TTA\Polyp", domain, "anns", f"{split}.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
            for sample in data:
                text_list.append(sample["prompts"]["p6"])


# analyze_descriptions_strict(text_list)
# count = ['eight', 'eleven', 'five', 'four', 'nine', 'one', 'seven', 'six', 'ten', 'thirteen', 'three', 'two']
count = ["single", "multi"]
size = ['large', 'medium', 'small', 'tiny']
color = ['black', 'brown', 'gray', 'green', 'grey', 'orange', 'peach', 'pink', 'purple', 'red', 'silver', 'tan', 'white', 'yellow']
shape = ['circle', 'ear', 'end', 'flat', 'heart', 'hexagon', 'kidney', 'mouth',
        'octagon', 'ossification', 'oval', 'ovoid','rectangle', 'rectangular',
         'right', 'round', 'semicircle', 'square', 'stomach', 'teardrop', 'teat', 'thumb', 'triangle', 'triangular']
position = ['top', 'bottom', 'left', 'right', 'top left', 'top right', 'bottom left', 'bottom right', 'center']

slot_db = {
    "count": [f"{c} polyp" for c in count],
    "size": [f"{s} polyp" for s in size],
    "color": [f"{c} polyp" for c in color],
    "shape": [f"{s} polyp" for s in shape],
    "position": [f"polyp at {p}" for p in position]
}


from networks.PraNet_Res2Net_TTA import BERTModel
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(r"H:\zjn\model\cxr-bert1", trust_remote_code=True)
text_encoder = BERTModel(r"H:\zjn\model\cxr-bert1", 768).cuda()
text_features = {}
for slot, texts in slot_db.items():
    temp_list = []
    for t in texts:
        token_output = tokenizer.encode_plus(t, padding=False,
                                              # max_length=24,
                                              truncation=True,
                                              return_attention_mask=True,
                                              return_tensors='pt')
        token, mask = token_output['input_ids'], token_output['attention_mask']
        text = {'input_ids': token.cuda().long(), 'attention_mask': mask.cuda().long()}
        text_output = text_encoder(text['input_ids'], text['attention_mask'])
        text_embeds, text_project = text_output['feature'], text_output['project']
        temp_list.append(text_embeds[-1])
    text_features[slot] = temp_list
torch.save(text_features, "./polyp_slot_features_1.pt")







