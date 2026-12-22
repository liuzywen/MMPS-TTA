import torch
import torch.nn as nn
import torch.nn.functional as F
from .Res2Net_v1b_TTA import res2net50_v1b_26w_4s
from einops import rearrange
import sys
sys.path.append(r'H:\zjn\code\TTA\VPTTA-main\POLYP\utils')
from utils.convert import AdaBN
import math
import warnings
warnings.filterwarnings("ignore")

norm = nn.BatchNorm2d
# norm = AdaBN
from transformers import AutoModel
from torch.distributions.uniform import Uniform
import torch
import torch.nn as nn
import torch.nn.functional as F

def feature_noise(x, uniform_range=0.05):
    """
    在特征上加无参数噪声 (FeatureNoise)
    Args:
        x: [B, C, H, W] 特征
        uniform_range: 噪声范围
    """
    noise = torch.empty_like(x).uniform_(-uniform_range, uniform_range)
    return x + noise


class SemanticCrossAttention(nn.Module):
    def __init__(self, token_dim, embed_dim=1024, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim

        # 统一投影到 embed_dim
        # self.proj_img = nn.Linear(img_dim, embed_dim)
        self.proj_token = nn.Linear(token_dim, embed_dim)

        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, img_feat, semantic_token):
        """
        img_feat: [B, C_img, H, W]   图像特征
        semantic_token: [B, C_token]  语义 token
        """
        B, C, H, W = img_feat.shape
        N = H * W

        # [B, N, C_img] -> 投影到 embed_dim
        img_tokens = img_feat.flatten(2).permute(0, 2, 1)     # [B, N, C_img]
        # img_tokens_proj = self.proj_img(img_tokens)           # [B, N, embed_dim]

        # token: [B, C_token] -> [B, 1, embed_dim]
        token_proj = self.proj_token(semantic_token).unsqueeze(1)

        # cross-attention: 图像特征作为 Q, token作为 K/V
        attn_output, attn_weights = self.attn(
            query=img_tokens,   # [B, N, embed_dim]
            key=token_proj,          # [B, 1, embed_dim]
            value=token_proj         # [B, 1, embed_dim]
        )  # attn_output: [B, N, embed_dim]

        # 融合增强
        fused_tokens = img_tokens + attn_output  # 残差连接

        # 投影回原始维度
        fused_tokens = fused_tokens.permute(0, 2, 1).reshape(B, self.embed_dim, H, W)
        return fused_tokens, attn_weights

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


import torch
import torch.nn.functional as F

def param_free_token_patch_fusion(feat_map, semantic_tokens,
                                  temp=0.07, lambda_residual=0.5,
                                  detach_tokens=True, eps=1e-6):
    """
    Param-free cross-attention-like fusion:
       - feat_map: [B, C, H, W]  (encoder last layer features)
       - semantic_tokens: [B, K, D]  (LLM hidden summary tokens, e.g. averaged last-layer -> [B, D])
            or [B, D] (one token)  -> will be expanded to [B,1,D]
    Returns:
       adapted_feat: [B, C, H, W]
    Notes:
       - D can differ from C; we L2-normalize both and then (optionally) linearly map token->C via
         a fixed orthonormal mapping if you insist on strict no-parameters we do a simple crop/pad or PCA offline.
       - This implementation assumes D == C for simplicity. If not equal see notes below.
    """
    B, C, H, W = feat_map.shape
    N = H * W

    # tokens shape normalization
    if semantic_tokens.dim() == 2:  # [B, D]
        semantic_tokens = semantic_tokens.unsqueeze(1)  # [B,1,D]
    B2, K, D = semantic_tokens.shape
    assert B2 == B

    # Optionally detach tokens so no grad flows back to LLM
    if detach_tokens:
        semantic_tokens = semantic_tokens.detach()

    # Flatten patches: [B, N, C]
    patches = feat_map.permute(0, 2, 3, 1).reshape(B, N, C)

    # If token dim != feat dim, do a simple (parameter-free) resize:
    # - if D > C: truncate tokens' dims
    # - if D < C: pad with zeros
    if D != C:
        if D > C:
            tokens_adj = semantic_tokens.mean(dim=-1, keepdim=True).expand(-1, -1, C)
            # tokens_adj = semantic_tokens[:, :, :C]  # truncate
        else:
            pad = torch.zeros(B, K, C - D, device=semantic_tokens.device, dtype=semantic_tokens.dtype)
            tokens_adj = torch.cat([semantic_tokens, pad], dim=-1)
    else:
        tokens_adj = semantic_tokens  # [B, K, C]

    # L2 normalize tokens and patches
    patches_norm = F.normalize(patches, p=2, dim=-1, eps=eps)  # [B, N, C]
    tokens_norm = F.normalize(tokens_adj, p=2, dim=-1, eps=eps)  # [B, K, C]

    # compute token->patch affinity (K x N): attn = softmax( tokens @ patches^T / temp )
    # tokens_norm: [B, K, C], patches_norm: [B, N, C]
    # compute raw scores: [B, K, N]
    scores = torch.einsum('bkc,bnc->bkn', tokens_norm, patches_norm) / (temp + 1e-9)

    # softmax over tokens or over spatial? we want tokens explaining each patch, so softmax over K (tokens)
    # Option A: softmax over K -> how much each token contributes to a patch
    attn_tok2patch = F.softmax(scores, dim=1)  # [B, K, N]

    # compute context_per_patch: sum_k attn[k,i] * token_k  -> shape [B, N, C]
    # first transpose attn to [B, N, K], then einsum
    attn_t = attn_tok2patch.permute(0, 2, 1)  # [B, N, K]
    context = torch.einsum('bnk,bkc->bnc', attn_t, tokens_adj)  # [B, N, C]

    # Optionally normalize context
    context = F.normalize(context, p=2, dim=-1, eps=eps)

    # residual: add scaled context to original patches (dot product scale could be used)
    adapted_patches = patches + lambda_residual * context  # [B, N, C]

    # reshape back
    adapted_feat = adapted_patches.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
    return adapted_feat



class PraNet_no_text(nn.Module):
    # res2net based encoder decoder
    def __init__(self, channel=32, warm_n=5):
        super(PraNet_no_text, self).__init__()
        # ---- ResNet Backbone ----
        self.resnet = res2net50_v1b_26w_4s(pretrained=False, warm_n=warm_n)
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
        # self.ra2_conv1 = BasicConv2d(512, 64, kernel_size=1, norm=nn.BatchNorm2d)
        # self.ra2_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=nn.BatchNorm2d)
        # self.ra2_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=nn.BatchNorm2d)
        # self.ra2_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1, norm=nn.BatchNorm2d)
        self.ra2_conv1 = BasicConv2d(512, 64, kernel_size=1, norm=nn.BatchNorm2d)
        self.ra2_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=norm)
        self.ra2_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1, norm=norm)
        self.ra2_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1, norm=norm)

        # self.cross_att = SemanticCrossAttention(token_dim=2560, embed_dim=2048)

    def change_BN_status(self, new_sample=True):
        for nm, m in self.named_modules():
            if isinstance(m, AdaBN):
                m.new_sample = new_sample

    def change_34_status(self, stat=False):
        for nm, m in self.named_modules():
            if isinstance(m, AdaBN):
                m.stat = stat

    def forward_from_layer2(self, adapted_layer2_feat, x_original, layer_index):
        """
        adapted_layer2_feat: FiLM 调整后的 layer2 输出 [B, C=512, H=44, W=44]
        x_original: 原始输入图像，用于重新跑前面必要的层（比如 x1 用到 skip connection）
        """
        # 1. 从原始输入跑到 layer1 输出
        x = self.resnet.conv1(x_original)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)  # bs, 64, 88, 88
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

        ra2_feat = self.ra2_conv4(x)
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8,
                                      mode='bilinear')  # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)


        # 对drop后的特征过解码器
        # x4 = x4_base
        # x2_rfb = self.rfb2_1(x2)  # channel -> 32
        # x3_rfb = self.rfb3_1(x3)  # channel -> 32
        # x4_rfb = self.rfb4_1(x4)  # channel -> 32
        #
        # ra5_feat = self.agg1(x4_rfb, x3_rfb, x2_rfb)
        # lateral_map_5 = F.interpolate(ra5_feat, scale_factor=8,
        #                               mode='bilinear')  # NOTES: Sup-1 (bs, 1, 44, 44) -> (bs, 1, 352, 352)
        #
        # # ---- reverse attention branch_4 ----
        # crop_4 = F.interpolate(ra5_feat, scale_factor=0.25, mode='bilinear')
        # x = -1 * (torch.sigmoid(crop_4)) + 1
        # x = x.expand(-1, 2048, -1, -1).mul(x4)
        # x = self.ra4_conv1(x)
        # x = F.relu(self.ra4_conv2(x))
        # x = F.relu(self.ra4_conv3(x))
        # x = F.relu(self.ra4_conv4(x))
        #
        # ra4_feat = self.ra4_conv5(x)
        # x = ra4_feat + crop_4
        # lateral_map_4 = F.interpolate(x, scale_factor=32,
        #                               mode='bilinear')  # NOTES: Sup-2 (bs, 1, 11, 11) -> (bs, 1, 352, 352)
        #
        # # ---- reverse attention branch_3 ----
        # crop_3 = F.interpolate(x, scale_factor=2, mode='bilinear')
        # x = -1 * (torch.sigmoid(crop_3)) + 1
        # x = x.expand(-1, 1024, -1, -1).mul(x3)
        # x = self.ra3_conv1(x)
        # x = F.relu(self.ra3_conv2(x))
        # x = F.relu(self.ra3_conv3(x))
        #
        # ra3_feat = self.ra3_conv4(x)
        # x = ra3_feat + crop_3
        # lateral_map_3 = F.interpolate(x, scale_factor=16,
        #                               mode='bilinear')  # NOTES: Sup-3 (bs, 1, 22, 22) -> (bs, 1, 352, 352)
        #
        # # ---- reverse attention branch_2 ----
        # crop_2 = F.interpolate(x, scale_factor=2, mode='bilinear')
        # x = -1 * (torch.sigmoid(crop_2)) + 1
        # x = x.expand(-1, 512, -1, -1).mul(x2)
        # x = self.ra2_conv1(x)
        # x = F.relu(self.ra2_conv2(x))
        # x = F.relu(self.ra2_conv3(x))
        #
        # ra2_feat = self.ra2_conv4(x)
        # x = ra2_feat + crop_2
        # lateral_map_2_orig = F.interpolate(x, scale_factor=8,
        #                               mode='bilinear')  # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)
        # return lateral_map_2, lateral_map_2_orig
        return lateral_map_2

    def forward(self, x):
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


        ra2_feat = self.ra2_conv4(x)
        x = ra2_feat + crop_2
        lateral_map_2 = F.interpolate(x, scale_factor=8, mode='bilinear')   # NOTES: Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        return lateral_map_2


if __name__ == '__main__':
    ras = PraNet().cuda()
    input_tensor = torch.randn(1, 3, 352, 352).cuda()

    out = ras(input_tensor)