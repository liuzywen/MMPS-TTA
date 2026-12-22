import torch
import torch.nn as nn
import torch.nn.functional as F
from .Res2Net_v1b_TTA import res2net50_v1b_26w_4s
from einops import rearrange
import sys
sys.path.append(r'H:\zjn\code\TTA\VPTTA-main\POLYP\utils')
from utils.convert import AdaBN
from transformers import AutoTokenizer
import math
import warnings
warnings.filterwarnings("ignore")

norm = nn.BatchNorm2d

from transformers import AutoModel

count = ['eight', 'eleven', 'five', 'four', 'nine', 'one', 'seven', 'six', 'ten', 'thirteen', 'three', 'two']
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
class BERTModel(nn.Module):

    def __init__(self, bert_type, project_dim):

        super(BERTModel, self).__init__()

        self.model = AutoModel.from_pretrained(bert_type,output_hidden_states=True,trust_remote_code=True)
        self.project_head = nn.Sequential(
            nn.Linear(768, project_dim),
            nn.LayerNorm(project_dim),
            nn.GELU(),
            nn.Linear(project_dim, project_dim)
        )
        # freeze the parameters
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, input_ids, attention_mask):

        output = self.model(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True,return_dict=True)
        # get 1+2+last layer
        last_hidden_states = torch.stack([output['hidden_states'][1], output['hidden_states'][2], output['hidden_states'][-1]]) # n_layer, batch, seqlen, emb_dim
        embed = last_hidden_states.permute(1,0,2,3).mean(2).mean(1) # pooling
        embed = self.project_head(embed)

        return {'feature':output['hidden_states'],'project':embed}

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout=0, max_len: int = 5000) -> None:
        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # size=(1, L, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        #  output = word_embedding + positional_embedding
        x = x + nn.Parameter(self.pe[:, :x.size(1)], requires_grad=False)  # size = [batch, L, d_model]
        return self.dropout(x)  # size = [batch, L, d_model]

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, norm=norm):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = norm(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        return x


class aggregation(nn.Module):
    # dense aggregation, it can be replaced by other aggregation previous, such as DSS, amulet, and so on.
    # used after MSF
    def __init__(self, channel):
        super(aggregation, self).__init__()
        self.relu = nn.ReLU(True)

        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2*channel, 2*channel, 3, padding=1)

        self.conv_concat2 = BasicConv2d(2*channel, 2*channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv4 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3*channel, 1, 1)

    def forward(self, x1, x2, x3):
        x1_1 = x1
        x2_1 = self.conv_upsample1(self.upsample(x1)) * x2
        x3_1 = self.conv_upsample2(self.upsample(self.upsample(x1))) \
               * self.conv_upsample3(self.upsample(x2)) * x3

        x2_2 = torch.cat((x2_1, self.conv_upsample4(self.upsample(x1_1))), 1)
        x2_2 = self.conv_concat2(x2_2)

        x3_2 = torch.cat((x3_1, self.conv_upsample5(self.upsample(x2_2))), 1)
        x3_2 = self.conv_concat3(x3_2)

        x = self.conv4(x3_2)
        x = self.conv5(x)

        return x


class PraNet(nn.Module):
    # res2net based encoder decoder
    def __init__(self, channel=32, warm_n=5):
        super(PraNet, self).__init__()
        # ---- ResNet Backbone ----
        self.slot_db = slot_db
        self.tokenizer = AutoTokenizer.from_pretrained(r"H:\zjn\model\cxr-bert1", trust_remote_code=True)
        self.resnet = res2net50_v1b_26w_4s(pretrained=False, warm_n=warm_n)
        self.text_encoder = BERTModel(r"H:\zjn\model\cxr-bert1", 768)
        # ---- Receptive Field Block like module ----
        self.rfb2_1 = RFB_modified(512, channel)
        self.rfb3_1 = RFB_modified(1024, channel)
        self.rfb4_1 = RFB_modified(2048, channel)
        # ---- Partial Decoder ----
        self.agg1 = aggregation(channel)
        # ---- reverse attention branch 4 ----
        self.ra4_conv1 = BasicConv2d(2048, 256, kernel_size=1)
        self.ra4_conv2 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv3 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv4 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv5 = BasicConv2d(256, 1, kernel_size=1)
        # ---- reverse attention branch 3 ----
        self.ra3_conv1 = BasicConv2d(1024, 64, kernel_size=1)
        self.ra3_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1)
        # ---- reverse attention branch 2 ----
        self.ra2_conv1 = BasicConv2d(512, 64, kernel_size=1, norm=nn.BatchNorm2d)
        self.ra2_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=nn.BatchNorm2d)
        self.ra2_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=nn.BatchNorm2d)
        self.ra2_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1, norm=nn.BatchNorm2d)

        self.fuse1 = nn.MultiheadAttention(embed_dim=256, num_heads=4, batch_first=True)
        self.fuse2 = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.fuse3 = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        self.text_project1 = nn.Sequential(
            nn.Conv1d(24, 24, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Linear(768, 256),
            nn.LeakyReLU(),
        )
        self.text_project2 = nn.Sequential(
            nn.Conv1d(24, 12, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Linear(768, 64),
            nn.LeakyReLU(),
        )
        self.text_project3 = nn.Sequential(
            nn.Conv1d(24, 9, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Linear(768, 64),
            nn.LeakyReLU(),
        )
        self.vis_pos1 = PositionalEncoding(256)
        self.txt_pos1 = PositionalEncoding(256, max_len=24)
        self.vis_pos2 = PositionalEncoding(64)
        self.txt_pos2 = PositionalEncoding(64, max_len=24)
        self.vis_pos3 = PositionalEncoding(64)
        self.txt_pos3 = PositionalEncoding(64, max_len=24)

    def change_BN_status(self, new_sample=True):
        for nm, m in self.named_modules():
            if isinstance(m, AdaBN):
                m.new_sample = new_sample

    def change_34_status(self, stat=False):
        for nm, m in self.named_modules():
            if isinstance(m, AdaBN):
                m.stat = stat

    def pad_or_pool(self, feat, target_len=24):
        """Pad or pool text feature to fixed length = 24"""
        B, L, C = feat.shape
        if L == target_len:
            return feat
        elif L < target_len:
            pad_len = target_len - L
            pad_tensor = torch.zeros(B, pad_len, C, device=feat.device)
            return torch.cat([feat, pad_tensor], dim=1)
        else:
            feat = feat.transpose(1, 2)  # [B, C, L]
            feat = F.adaptive_avg_pool1d(feat, target_len)  # [B, C, 24]
            return feat.transpose(1, 2)  # [B, 24, C]

    def retrieve_text_with_attention(self, x, text_features, fuse, vis_pos, txt_pos, position_thresh=0.2, topk_pos=1):
        """
        Args:
            x: 图像特征 [B, C, H, W]
            text_features: dict {slot: list of [1, L, C]}
            fuse: cross-attention 模块 (nn.MultiheadAttention 封装)
            vis_pos, txt_pos: 位置编码函数
            position_thresh: float, 位置 slot 的阈值
            topk_pos: int, 如果没超过阈值，取最高的前k个
        Return:
            selected_texts: dict {slot: list of [1, L, C]}，保留原始长度
        """
        device = x.device
        B, C, H, W = x.shape
        x_flat = rearrange(x, 'b c h w -> b (h w) c')  # [B, HW, C]
        q_final = vis_pos(x_flat)


        selected_texts = {}
        fused_list = []

        for slot, slot_list in text_features.items():
            cls_token_list = []
            for text_seq_feat in slot_list:
                cls_token = text_seq_feat[:, 0, :]  # Shape: [1, 768]
                cls_token_list.append(cls_token)
            slot_cls_tokens = torch.cat(cls_token_list, dim=0).to(device)
            C_img = x.shape[1]  # 图像特征的通道数, e.g., 256
            C_txt = slot_cls_tokens.shape[1]  # 文本特征的维度, 768

            if C_txt != C_img:
                N_text = slot_cls_tokens.shape[0]
                x_reshaped = slot_cls_tokens.unsqueeze(1)
                pooled_features = F.adaptive_avg_pool1d(x_reshaped, output_size=C_img)
                slot_cls_tokens = pooled_features.squeeze(1)  # -> [N, 256]
            q_reshaped = q_final.squeeze(0)  # [HW, C_img]
            # [HW, C_img] @ [C_img, N_text] -> [HW, N_text]
            similarity_matrix = torch.matmul(q_reshaped, slot_cls_tokens.t())
            scores = similarity_matrix.mean(dim=0)  # [N_text]

            if slot == "position":
                idxs = (scores >= position_thresh).nonzero(as_tuple=True)[0]
                if len(idxs) == 0:
                    idxs = scores.topk(topk_pos).indices  # fallback
            else:
                idxs = [scores.argmax().item()]  # 只取分数最高的

            # 用原始文本特征（不 pad）取结果
            selected_texts[slot] = [slot_list[i] for i in idxs]
            for t in selected_texts[slot]:
                fused_list.append(t.to(device))

                # 拼接所有 slot 的原始文本特征
        fused_text_feat = torch.cat(fused_list, dim=1)
        fused_text_feat = self.pad_or_pool(fused_text_feat)

        return fused_text_feat, selected_texts

    def retrieve_and_reconstruct_text(self, x, text_features, vis_pos, position_thresh=0.2, topk_pos=1):
        """
        [V2 - 模板化重组]
        检索每个slot的最佳文本，然后使用模板重构成一个连贯的句子，
        最后对这个新句子进行编码。

        Args:
            x: 图像特征 [B, C, H, W]
            text_features: dict {slot: list of [1, L, C]} - 完整的序列特征
            vis_pos: 图像位置编码函数
            ...
        Return:
            reconstructed_feat: [1, L_new, C] - 重构句子编码后的特征
            best_texts_info: dict {slot: str} - 检索出的最佳文本字符串 (用于调试)
        """
        device = x.device
        B, C, H, W = x.shape
        x_flat = rearrange(x, 'b c h w -> b (h w) c')
        q_final = vis_pos(x_flat)

        best_texts_info = {}  # 用于存储检索出的最佳字符串

        for slot, slot_list in text_features.items():
            # --- 1. 提取CLS Token并进行相似度计算 (与您之前的代码相同) ---
            cls_token_list = [text_seq_feat[:, 0, :] for text_seq_feat in slot_list]
            slot_cls_tokens_raw = torch.cat(cls_token_list, dim=0).to(device)  # [N_text, 768]

            # 使用池化降维
            C_img = x.shape[1]
            if slot_cls_tokens_raw.shape[1] != C_img:
                x_reshaped = slot_cls_tokens_raw.unsqueeze(1)
                pooled_features = F.adaptive_avg_pool1d(x_reshaped, output_size=C_img)
                slot_cls_tokens = pooled_features.squeeze(1)
            else:
                slot_cls_tokens = slot_cls_tokens_raw

            q_reshaped = q_final.squeeze(0)
            similarity_matrix = torch.matmul(q_reshaped, slot_cls_tokens.t())
            temperature = 0.1  # 超参数
            scaled_sim = similarity_matrix / temperature
            attn_weights = F.softmax(scaled_sim, dim=1)  # [HW, N_text]

            # 3. 聚合得到最终分数
            #    现在，每个文本的分数，是它从所有图像像素那里“拉拢”到的总注意力权重
            scores = attn_weights.mean(dim=0)  # [N_text]
            # scores = similarity_matrix.mean(dim=0)
            # scores = torch.softmax(scores, dim=0)

            # --- 2. 找出最佳索引 (与您之前的代码相同) ---
            if slot == "position":
                idxs_tensor = (scores >= position_thresh).nonzero(as_tuple=True)[0]
                if len(idxs_tensor) == 0:
                    idxs_tensor = scores.topk(topk_pos).indices
            else:
                idxs_tensor = [scores.argmax()]

            # --- 3. [核心修改] 根据索引，从 self.slot_db 中获取文本字符串 ---
            original_texts_for_slot = self.slot_db[slot]

            # 处理 position 可能有多个索引的情况
            best_str_list = [original_texts_for_slot[i] for i in idxs_tensor]
            # 我们用逗号拼接多个位置，例如 "at top, at center"
            best_texts_info[slot] = ", ".join(best_str_list)

        # --- 4. [核心修改] 使用模板重构句子 ---
        # a. 提取关键词
        count_word = best_texts_info['count'].split()[0]
        size_word = best_texts_info['size'].split()[0]
        color_word = best_texts_info['color'].split()[0]
        shape_word = best_texts_info['shape'].split()[0]
        # position 比较特殊
        position_phrase = best_texts_info['position'].replace("polyp at ", "")

        # b. 应用模板
        reconstructed_sentence = f"{count_word} {size_word} {color_word} {shape_word} polyp, located in {position_phrase} of the image."
        # print(f"[Debug] Reconstructed Sentence: {reconstructed_sentence}")

        # --- 5. [核心修改] 对新句子进行编码 ---
        #    这部分代码与您构建.pt文件时的编码逻辑完全一样
        token_output = self.tokenizer.encode_plus(
            reconstructed_sentence,
            padding='max_length',  # 或者 False
            max_length=24,  # 确保与模型后续层兼容
            truncation=True,
            return_tensors='pt'
        )
        token, mask = token_output['input_ids'], token_output['attention_mask']
        text = {'input_ids': token.cuda().long(), 'attention_mask': mask.cuda().long()}

        # 通过文本编码器
        text_output = self.text_encoder(text['input_ids'], text['attention_mask'])
        text_embeds, text_project = text_output['feature'], text_output['project']

        # 最终的特征是最后一层的输出
        reconstructed_feat = text_embeds[-1]  # Shape: [1, L_new, C_bert]

        return reconstructed_feat

    def forward_from_layer2(self, adapted_layer2_feat, x_original, layer_index, text_db, position_thresh, topk_pos, text):
        """
        adapted_layer2_feat: FiLM 调整后的 layer2 输出 [B, C=512, H=44, W=44]
        x_original: 原始输入图像，用于重新跑前面必要的层（比如 x1 用到 skip connection）
        """
        # 1. 从原始输入跑到 layer1 输出
        # x = self.resnet.conv1(x_original)
        # x = self.resnet.bn1(x)
        # x = self.resnet.relu(x)
        # x = self.resnet.maxpool(x)  # bs, 64, 88, 88
        if layer_index == 0:
            x = adapted_layer2_feat
            x1 = self.resnet.layer1(x)
            x2 = self.resnet.layer2(x1)
        if layer_index == 1:
            x1 = adapted_layer2_feat  # bs, 256, 88, 88
            # 2. 用 FiLM 后的 layer2 特征替换
            x2 = self.resnet.layer2(x1)  # bs, 512, 44, 44
        if layer_index == 2:
            x1 = self.resnet.layer1(x)  # bs, 256, 88, 88

            # 2. 用 FiLM 后的 layer2 特征替换
            x2 = adapted_layer2_feat  # bs, 512, 44, 44

        x3 = self.resnet.layer3(x2)  # bs, 1024, 22, 22
        x4 = self.resnet.layer4(x3)

        # text_output = self.text_encoder(text['input_ids'], text['attention_mask'])
        # text_embeds, text_project = text_output['feature'], text_output['project']
        # text = text_embeds[-1]
        x2_rfb = self.rfb2_1(x2)  # channel -> 32
        x3_rfb = self.rfb3_1(x3)  # channel -> 32
        x4_rfb = self.rfb4_1(x4)  # channel -> 32

        ra5_feat = self.agg1(x4_rfb, x3_rfb, x2_rfb)
        lateral_map_5 = F.interpolate(ra5_feat, scale_factor=8,
                                      mode='bilinear')  # NOTES: Sup-1 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_4 ----
        crop_4 = F.interpolate(ra5_feat, scale_factor=0.25, mode='bilinear')
        x = -1 * (torch.sigmoid(crop_4)) + 1
        x = x.expand(-1, 2048, -1, -1).mul(x4)
        x = self.ra4_conv1(x)
        x = F.relu(self.ra4_conv2(x))
        x = F.relu(self.ra4_conv3(x))
        x = F.relu(self.ra4_conv4(x))

        # text, _ = self.retrieve_text_with_attention(x=x, text_features=text_db, fuse=self.fuse1, vis_pos=self.vis_pos1,
        #                                             txt_pos=self.txt_pos1, position_thresh=position_thresh, topk_pos=topk_pos)
        if text != None:
            text_output = self.text_encoder(text['input_ids'], text['attention_mask'])
            text_embeds, text_project = text_output['feature'], text_output['project']
            text = text_embeds[-1]
        else:
            text, _ = self.retrieve_text_with_attention(x=x, text_features=text_db, fuse=self.fuse1,
                                                        vis_pos=self.vis_pos1,txt_pos=self.txt_pos1, position_thresh=position_thresh, topk_pos=topk_pos)
            # text = self.retrieve_and_reconstruct_text(x=x, text_features=text_db, vis_pos=self.vis_pos1, position_thresh=position_thresh, topk_pos=topk_pos)
        text1 = self.text_project1(text)
        h, w = x.shape[-2], x.shape[-1]
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse1(self.vis_pos1(x), self.txt_pos1(text1), text1)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra4_feat = self.ra4_conv5(x)
        x = ra4_feat + crop_4
        lateral_map_4 = F.interpolate(x, scale_factor=32,
                                      mode='bilinear')  # NOTES: Sup-2 (bs, 1, 11, 11) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_3 ----
        crop_3 = F.interpolate(x, scale_factor=2, mode='bilinear')
        x = -1 * (torch.sigmoid(crop_3)) + 1
        x = x.expand(-1, 1024, -1, -1).mul(x3)
        x = self.ra3_conv1(x)
        x = F.relu(self.ra3_conv2(x))
        x = F.relu(self.ra3_conv3(x))

        h, w = x.shape[-2], x.shape[-1]
        text2 = self.text_project2(text)
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse2(self.vis_pos2(x), self.txt_pos2(text2), text2)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra3_feat = self.ra3_conv4(x)
        x = ra3_feat + crop_3
        lateral_map_3 = F.interpolate(x, scale_factor=16,
                                      mode='bilinear')  # NOTES: Sup-3 (bs, 1, 22, 22) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_2 ----
        crop_2 = F.interpolate(x, scale_factor=2, mode='bilinear')
        x = -1 * (torch.sigmoid(crop_2)) + 1
        x = x.expand(-1, 512, -1, -1).mul(x2)
        x = self.ra2_conv1(x)
        x = F.relu(self.ra2_conv2(x))
        x = F.relu(self.ra2_conv3(x))

        h, w = x.shape[-2], x.shape[-1]
        text3 = self.text_project3(text)
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse3(self.vis_pos3(x), self.txt_pos3(text3), text3)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra2_feat = self.ra2_conv4(x)
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8,
                                      mode='bilinear')  # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        return lateral_map_2, text  # lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2
    def forward(self, x, text):
        text_output = self.text_encoder(text['input_ids'], text['attention_mask'])
        text_embeds, text_project = text_output['feature'], text_output['project']
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)      # bs, 64, 88, 88
        # ---- low-level features ----
        x1 = self.resnet.layer1(x)      # bs, 256, 88, 88
        x2 = self.resnet.layer2(x1)     # bs, 512, 44, 44

        x3 = self.resnet.layer3(x2)     # bs, 1024, 22, 22
        x4 = self.resnet.layer4(x3)     # bs, 2048, 11, 11
        x2_rfb = self.rfb2_1(x2)        # channel -> 32
        x3_rfb = self.rfb3_1(x3)        # channel -> 32
        x4_rfb = self.rfb4_1(x4)        # channel -> 32

        ra5_feat = self.agg1(x4_rfb, x3_rfb, x2_rfb)
        lateral_map_5 = F.interpolate(ra5_feat, scale_factor=8, mode='bilinear')    # NOTES: Sup-1 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_4 ----
        crop_4 = F.interpolate(ra5_feat, scale_factor=0.25, mode='bilinear')
        x = -1*(torch.sigmoid(crop_4)) + 1
        x = x.expand(-1, 2048, -1, -1).mul(x4)
        x = self.ra4_conv1(x)
        x = F.relu(self.ra4_conv2(x))
        x = F.relu(self.ra4_conv3(x))
        x = F.relu(self.ra4_conv4(x))

        text1 = self.text_project1(text_embeds[-1])
        h, w = x.shape[-2], x.shape[-1]
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse1(self.vis_pos1(x), self.txt_pos1(text1), text1)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra4_feat = self.ra4_conv5(x)
        x = ra4_feat + crop_4
        lateral_map_4 = F.interpolate(x, scale_factor=32, mode='bilinear')  # NOTES: Sup-2 (bs, 1, 11, 11) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_3 ----
        crop_3 = F.interpolate(x, scale_factor=2, mode='bilinear')
        x = -1*(torch.sigmoid(crop_3)) + 1
        x = x.expand(-1, 1024, -1, -1).mul(x3)
        x = self.ra3_conv1(x)
        x = F.relu(self.ra3_conv2(x))
        x = F.relu(self.ra3_conv3(x))

        h, w = x.shape[-2], x.shape[-1]
        text2 = self.text_project2(text_embeds[-1])
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse2(self.vis_pos2(x), self.txt_pos2(text2), text2)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra3_feat = self.ra3_conv4(x)
        x = ra3_feat + crop_3
        lateral_map_3 = F.interpolate(x, scale_factor=16, mode='bilinear')  # NOTES: Sup-3 (bs, 1, 22, 22) -> (bs, 1, 352, 352)

        # ---- reverse attention branch_2 ----
        crop_2 = F.interpolate(x, scale_factor=2, mode='bilinear')
        x = -1*(torch.sigmoid(crop_2)) + 1
        x = x.expand(-1, 512, -1, -1).mul(x2)
        x = self.ra2_conv1(x)
        x = F.relu(self.ra2_conv2(x))
        x = F.relu(self.ra2_conv3(x))

        h, w = x.shape[-2], x.shape[-1]
        text3 = self.text_project3(text_embeds[-1])
        x = rearrange(x, 'b c h w -> b (h w) c')
        x, _ = self.fuse3(self.vis_pos3(x), self.txt_pos3(text3), text3)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

        ra2_feat = self.ra2_conv4(x)
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8, mode='bilinear')   # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        return lateral_map_2#lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2


if __name__ == '__main__':
    ras = PraNet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    out = ras(input_tensor)