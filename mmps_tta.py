import os
import torch
import math
import numpy as np
from tqdm import tqdm
import argparse, sys, datetime
from config import Logger
from torch.autograd import Variable
from utils.metrics import calculate_metrics
from utils.convert import AdaBN
from utils.FiLMMapper import FiLMMapper
from networks.PraNet_Res2Net import PraNet_ori
from networks.PraNet_Res2Net_TTA import PraNet
from networks.PraNet_Res2Net_TTA_no_text import PraNet_no_text
from torch.utils.data import DataLoader
from dataloaders.My_Polyp_dataset import POLYP_dataset
from dataloaders.convert_csv_to_list import convert_labeled_list
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from utils.utils import consistency_weight
import random
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

import warnings
from utils.utils import visualize_umap
warnings.filterwarnings("ignore")

torch.set_num_threads(1)


class VPTTA:
    def __init__(self, config):
        # Save Log
        self.set_seed(2025)
        self.original_text = False
        self.no_text = config.no_text
        self.source = config.Source_Dataset
        self.target = "CVC"
        # Data Loading
        target_test_json_path = {}
        for target in config.Target_Dataset:
            json_list = []
            json_list.append(os.path.join(config.dataset_root, target, 'anns/train.json'))
            json_list.append(os.path.join(config.dataset_root, target, 'anns/test.json'))
            json_list.append(os.path.join(config.dataset_root, target, 'anns/val.json'))
            target_test_json_path[target] = json_list
        # ts_img_list, ts_label_list = convert_labeled_list(config.dataset_root, target_test_csv)
        self.target_test_dataset = POLYP_dataset(config.dataset_root, target_test_json_path,
                                            config.image_size)
        self.target_test_loader = DataLoader(dataset=self.target_test_dataset,
                                             batch_size=config.batch_size,
                                             shuffle=False,
                                             pin_memory=False,
                                             drop_last=False,
                                             num_workers=config.num_workers)
        self.image_size = config.image_size

        # Model
        self.load_model = config.model_root # Pre-trained Source Model
        self.in_ch = config.in_ch
        self.out_ch = config.out_ch

        # Optimizer
        self.optim = config.optimizer
        self.lr = config.lr
        self.momentum = config.momentum
        self.betas = (config.beta1, config.beta2)
        self.weight_decay = config.weight_decay

        # GPU
        self.device = config.device

        # Warm-up
        self.warm_n = config.warm_n

        # Prompt
        self.prompt_alpha = config.prompt_alpha
        self.iters = config.iters


        # Memory Bank
        self.neighbor = config.neighbor

        model_id = r"H:\zjn\model\medgemma"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.medgemma_model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map=None,
        ).to(self.device)
        for param in self.medgemma_model.parameters():
            param.requires_grad = False
        self.top_k_patches = 1024  # 取前K个风格相关patch  256
        self.patch_proj_dim = 256  # patch降维后的维度
        self.threshold = 0.9999

        self.text_retrieval_prob = 1
        self.text_topk = config.topk
        self.text_t = config.t
        # print(f"th = {self.threshold}")
        # self.t = config.t
        self.weight = [140, 20, 20]

        # self.memory_bank_size = 256  # 记忆库大小，是一个超参数
        # feature_dim = 256  # layer1的通道数
        # self.style_mean_memory = torch.zeros(self.memory_bank_size, feature_dim).to(self.device)
        # self.style_std_memory = torch.ones(self.memory_bank_size, feature_dim).to(self.device)
        # self.memory_bank_ptr = torch.zeros(1, dtype=torch.long).to(self.device)
        # self.k = 8
        # self.alpha = 0.5

        self.original_text = True
        self.text_db = torch.load(r"./polyp_slot_features.pt")
        self.film_mapper = FiLMMapper(
            # prompt_dim=self.prompt_dim,
            patch_feat_dim=self.patch_proj_dim,
            target_channels=256  # layer2输出通道数
        ).to(self.device)
        self.original_text = []
        self.retrived_text = []
        self.build_model(config.Source_Dataset)

        self.cons_w = consistency_weight(final_w=1.0, iters_per_epoch=len(self.target_test_loader),
                                    rampup_starts=0, rampup_ends=7, ramp_type='sigmoid_rampup')
        print('***' * 20)

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # 设置 CPU 随机种子
        torch.cuda.manual_seed_all(seed)  # 设置单个 GPU 随机种子
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def build_model(self, source):
        # self.prompt = Prompt(prompt_alpha=self.prompt_alpha, image_size=self.image_size).to(self.device)
        if self.no_text:
            self.model = PraNet_no_text(warm_n=self.warm_n).to(self.device)
        else:
            self.model = PraNet(warm_n=self.warm_n).to(self.device)
        self.ori_model = PraNet_ori().to(self.device)
        load_path = os.path.join(self.load_model, f'PraNet-{source}.pth')
        # load_path = os.path.join(self.load_model, source, 'pretrain-PraNet.pth')
        checkpoint = torch.load(load_path)
        self.model.load_state_dict(checkpoint, strict=True)
        self.ori_model.load_state_dict(checkpoint, strict=True)
        self.optimizer = torch.optim.AdamW(
            [
                # {"params": self.token_proj.parameters(), "lr": self.lr},  # 正常 lr
                {"params": self.film_mapper.parameters(), "lr": self.lr},
                # {"params": self.memory_bank.prompt_pool, "lr": self.lr},  # prompt_pool 单独 lr
            ],
            betas=self.betas,
            weight_decay=self.weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)


    def get_patch_features_from_resnet(self, resnet, x, layer_name='layer1'):
        """
        Runs input x through resnet up to layer_name and returns pooled patch features
        resnet: a torchvision-like resnet module with attributes conv1,bn1,relu,maxpool,layer1,layer2,...
        x: tensor [B,3,H,W]
        returns:
            feat_map: tensor [B, C, h, w]  (layer output)
            patches: tensor [B, N, proj_dim] pooled & projected (for similarity / keys)
        """
        # forward until layer2
        # perturbation = self.data_adaptor(x)
        # x = x + 0.1 * perturbation
        out = resnet.conv1(x)
        out = resnet.bn1(out)
        out = resnet.relu(out)
        out = resnet.maxpool(out)
        if layer_name == 'layer0':
            out = out
        if layer_name == 'layer1':
            out = resnet.layer1(out)
        if layer_name == 'layer2':
            out = resnet.layer1(out)
            out = resnet.layer2(out)
        if layer_name == 'layer3':
            out = resnet.layer1(out)
            out = resnet.layer2(resnet.layer1(out))
            out = resnet.layer3(out)
        else:
            pass
        feat_map = out  # [B, C, h, w]
        # feat_map = self.patch_proj_conv_in(feat_map)  # [B, proj_dim, h, w]
        # patches = feat_map.permute(0, 2, 3, 1).reshape(feat_map.shape[0], -1, feat_map.shape[1])
        proj = feat_map
        patches = proj.permute(0, 2, 3, 1).reshape(proj.shape[0], -1, proj.shape[1])
        return feat_map, patches

    def extract_style_token(self, images, model, processor, layers=[-4,-3,-2,-1]):
        model.eval()
        images = Image.open(images[0]).convert('RGB')
        with torch.no_grad():
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "You are an IMAGE STYLE ENCODER, not a diagnostic model. "
                                "Your role is to transform medical endoscopic images into internal hidden representations "
                                "that capture imaging STYLE only. "
                                "You MUST NOT produce any textual explanations, captions, or diagnoses. "
                                "Focus strictly on technical, low-level imaging properties:\n"
                                "- Illumination and lighting balance\n"
                                "- Color cast, white balance, and saturation bias\n"
                                "- Image sharpness, blur, and edge clarity\n"
                                "- Sensor or device-specific artifacts (specular highlights, rolling shutter, vignetting)\n"
                                "- Noise patterns and compression artifacts\n"
                                "- Global contrast and local boundary clarity\n\n"
                                "Do not encode lesion content, semantic labels, or anatomical meaning. "
                                "Your output must remain entirely inside hidden states for downstream retrieval and adaptation."
                            )
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Given this endoscopic image, encode only its STYLE characteristics "
                                "(lighting, color cast, blur, noise, device artifacts, and boundary clarity). "
                                "Do not produce any natural language output. "
                                "We will directly read your hidden states as style tokens."
                            )
                        },
                        {"type": "image", "image": images}
                    ]
                }
            ]

            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=False, tokenize=True,
                return_dict=True, return_tensors="pt"
            ).to(model.device, dtype=torch.float32)

            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states
            del outputs
            torch.cuda.empty_cache()
            # hs = torch.stack([hidden_states[i] for i in layers], dim=0).mean(dim=0)
            hs = hidden_states[-1]
            style_token = hs.mean(dim=1).float()
        return style_token  # [batch, 3, 352, 352]

    def adapt(self, x, patches, feat_map, selected_idx, text):
        device = x.device

        patch_pools = patches[0, selected_idx, :].to(device)  # [top_k, patch_proj_dim]
        gamma, beta = self.film_mapper(patch_pools)  # [top_k, C], [top_k, C]

        _, C, h, w = feat_map.shape
        # build delta tensors initialized zero
        delta_gamma_map = torch.zeros_like(feat_map).to(device)  # [1, C, h, w]
        delta_beta_map = torch.zeros_like(feat_map).to(device)

        for i, idx in enumerate(selected_idx):
            row = i // w
            col = i % w
            delta_gamma_map[0, :, row, col] = gamma[i]  # gamma[i] shape [C]
            delta_beta_map[0, :, row, col] = beta[i]

        smooth_conv = nn.Conv2d(C, C, kernel_size=3, padding=1, groups=C).to(device)
        with torch.no_grad():
            # initialize smoothing conv to average kernel
            weight = torch.zeros_like(smooth_conv.weight)
            for ch in range(C):
                weight[ch, 0, :, :] = 1.0 / 9.0
            smooth_conv.weight.copy_(weight)
            smooth_conv.bias.zero_()
        delta_gamma_map = smooth_conv(delta_gamma_map)
        delta_beta_map = smooth_conv(delta_beta_map)

        adapted_feat_map = feat_map * (1.0 + delta_gamma_map) + delta_beta_map
        if self.original_text:
            pred_logit = self.model.forward_from_layer2(adapted_feat_map, x, layer_index=1, text_db=self.text_db,
                                                        position_thresh=self.text_t, topk_pos=self.text_topk, text=text)
        else:
            pred_logit = self.model.forward_from_layer2(adapted_feat_map, x, layer_index=1, text_db=self.text_db,
                                                        position_thresh=self.text_t, topk_pos=self.text_topk, text=None)
        return pred_logit, adapted_feat_map

    def get_segmentation_consistency_loss(self, outputs_weak, outputs_strong, selection_mask=None):
        """
        [修改] 计算分割任务中的主动自举一致性损失。
        现在可以额外接收一个selection_mask，只在指定的像素上计算损失。

        Args:
            outputs_weak (torch.Tensor): 劣化视图的预测logits [B, C, H, W]。
            outputs_strong (torch.Tensor): 原始视图的预测logits [B, C, H, W]。
            selection_mask (torch.Tensor, optional):
                一个布尔型掩码，指定了只在哪些像素上计算损失。
                形状应为 [B, H, W]。默认为None，即在整张图上计算。
        """

        # 确保 strong_view 的预测不参与梯度计算
        outputs_strong = outputs_strong.detach()

        # 1. 计算概率和置信度 (不变)
        probs_strong = torch.sigmoid(outputs_strong)
        probs_weak = torch.sigmoid(outputs_weak)
        conf_strong = torch.abs(probs_strong - 0.5) + 0.5
        conf_weak = torch.abs(probs_weak - 0.5) + 0.5

        # 2. [修改] 创建最终的计算掩码
        # a. 首先计算置信度掩码
        confidence_mask = conf_strong.squeeze(1) > conf_weak.squeeze(1)  # [B, H, W]

        # b. 如果传入了 selection_mask，则将两者进行"与"运算
        if selection_mask is not None:
            # 确保 selection_mask 的尺寸与 confidence_mask 匹配
            # 这可能需要上采样
            if selection_mask.shape != confidence_mask.shape:
                # 假设 selection_mask 的形状是 [B, h, w] (小尺寸)
                # 我们需要把它上采样到 [B, H, W]
                selection_mask = F.interpolate(
                    selection_mask.float().unsqueeze(1),  # -> [B, 1, h, w]
                    size=confidence_mask.shape[1:],  # (H, W)
                    mode='nearest'
                ).squeeze(1).bool()  # -> [B, H, W]

            # 最终的掩码是两者的交集
            final_mask = confidence_mask & selection_mask
        else:
            # 如果没有传入 selection_mask，则只使用置信度掩码
            final_mask = confidence_mask

        # 3. 准备用于计算损失的张量 (现在使用 final_mask)
        outputs_weak_squeezed = outputs_weak.squeeze(1)
        probs_strong_squeezed = probs_strong.squeeze(1)

        selected_logits_weak = outputs_weak_squeezed[final_mask]
        selected_probs_strong = probs_strong_squeezed[final_mask]

        # 4. 计算损失 (不变)
        if selected_logits_weak.numel() == 0:
            return torch.tensor(0.0, device=outputs_weak.device)

        loss = F.binary_cross_entropy_with_logits(
            selected_logits_weak,
            selected_probs_strong
        )

        return loss

    def save_prediction_as_mask(
            self,
            prediction_tensor: torch.Tensor,
            save_path: str,
            threshold: float = 0.5
    ):
        """
        将模型的sigmoid输出张量，转换为二值黑白掩码图并保存。

        参数:
            prediction_tensor (torch.Tensor):
                模型的sigmoid输出，形状可以是 [B, C, H, W], [C, H, W], 或 [H, W]。
                我们假设对于分割任务，C=1。
            save_path (str):
                完整的保存路径，包含文件名和后缀 (例如, './masks/sample_01.png')。
            threshold (float):
                用于二值化的阈值，默认为0.5。
        """

        # --- 1. 数据预处理与验证 ---

        # a. 确保目录存在
        save_dir = os.path.dirname(save_path)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # b. 将张量移动到CPU，并切断计算图
        pred = prediction_tensor.detach().cpu()

        # c. 统一形状为 [H, W]
        #    处理可能存在的批次和通道维度
        if pred.ndim == 4:  # [B, C, H, W]
            # 假设 batch_size=1, channel=1
            pred = pred.squeeze(0).squeeze(0)
        elif pred.ndim == 3:  # [C, H, W]
            # 假设 channel=1
            pred = pred.squeeze(0)
        elif pred.ndim != 2:  # [H, W]
            raise ValueError(f"Unsupported tensor shape: {prediction_tensor.shape}")

        # --- 2. 二值化与格式转换 ---

        # a. 应用阈值，得到布尔型掩码 (True/False)
        binary_mask = pred > threshold

        # b. 将布尔型掩码转换为 'L' 模式图像需要的 uint8 格式
        #    True -> 255 (白色), False -> 0 (黑色)
        mask_to_save = binary_mask.numpy().astype(np.uint8) * 255

        # --- 3. 使用 Pillow 保存图像 ---

        # a. 从Numpy数组创建一个Pillow图像对象
        #    'L' 模式代表 8-bit 灰度图
        pil_image = Image.fromarray(mask_to_save, mode='L')

        # b. 保存为PNG文件
        try:
            pil_image.save(save_path)
            # print(f"Mask saved successfully to: {save_path}")
        except Exception as e:
            print(f"Error saving mask to {save_path}: {e}")

    def run(self, adapt=False):

        # Valid on Target
        """
            Replace your original testing loop with this function body (inside your class).
            Assumptions:
              - self.model has attribute .resnet (torchvision-like) used for get_patch_features
              - self.device is set
              - self.memory_bank is instance of Memory(key_dim=..., prompt_dim=...)
              - self.film_mapper is instance of FiLMMapper
              - self.extract_style_token(images, model, processor, prompt_module, device) exists and returns tensor [1, token_dim]
            """
        device = self.device

        metrics_test = [[], [], []]
        metric_dict = ['Dice', 'Enhanced_Align', 'Structure_Measure']
        progress_bar = tqdm(enumerate(self.target_test_loader), total=len(self.target_test_loader),
                            desc="Testing Progress")
        for batch, data in progress_bar:
            x, y, ori_img, text = data
            # x, y, ori_img = data
            x, y = Variable(x).to(device), Variable(y).to(device)

            if adapt:
                # set modes
                self.model.eval()
                # self.model.cross_att.train()
                # we train mapper/prompt only
                # self.film_mapper.train()
                # self.token_proj.train()
                self.film_mapper.train()
                self.model.change_BN_status(new_sample=True)

                # 1) get token from MedGemma (you provided function)
                # note: your function expects image file path - adapt if you pass tensors
                with torch.no_grad():
                    # If your extract_style_token takes PIL image path(s), adapt accordingly.
                    token_feat = self.extract_style_token(images=ori_img, model=self.medgemma_model,
                                                          processor=self.processor)
                    torch.cuda.empty_cache()
                    # Expect token_feat as np or torch. Convert to torch tensor on device
                    if isinstance(token_feat, np.ndarray):
                        token = torch.from_numpy(token_feat).to(device).float()  # [1, C_t]
                    elif isinstance(token_feat, torch.Tensor):
                        token = token_feat.to(device).float()
                    else:
                        token = torch.tensor(token_feat, device=device, dtype=torch.float)
                del token_feat
                # project token to smaller dim for key (learnable projection)
                # we keep a small linear proj on CPU/GPU (create if not present)
                # token_proj = self.token_proj(token)  # [1, patch_proj_dim]
                token_proj = F.adaptive_avg_pool1d(token.unsqueeze(0), self.patch_proj_dim).squeeze(0)
                feat_map, patches = self.get_patch_features_from_resnet(self.model.resnet, x, layer_name='layer1')
                H, W = feat_map.shape[-2], feat_map.shape[-1]
                # patches: [B, N, proj_dim] ; we assume B == 1 in TTA loop
                B, N, D = patches.shape
                assert B == 1, "TTA loop assumes batch size 1 for simplicity"

                # compute similarity between each patch and token
                # make token_proj broadcastable
                token_q = token_proj.unsqueeze(1)  # [1,1,proj_dim]
                sims = torch.sum(patches * token_q, dim=-1) / (
                        (patches.norm(dim=-1) * token_q.norm(dim=-1)) + 1e-8)  # [1,N]

                # alpha = 1.0
                # beta = 2.0
                # sims = alpha * torch.exp(-beta * (1.0 - sims))
                sims_np = sims.detach().cpu().numpy().reshape(-1)  # length N

                selected_idx = np.where(sims_np > self.threshold)[0]
                # 2) fallback: 如果一个都没选到，就取 top-k
                if len(selected_idx) == 0:
                    selected_idx = np.argpartition(-sims_np, self.top_k_patches)[:self.top_k_patches]
                # selected_idx = np.random.choice(len(sims_np), 1024, replace=False)
                nums = len(selected_idx)
                # 3) for each selected patch build joint key and retrieve fused prompt from memory


                patch_pools = patches[0, selected_idx, :].to(device)  # [top_k, patch_proj_dim]
                gamma, beta = self.film_mapper(patch_pools)  # [top_k, C], [top_k, C]
                _, C, h, w = feat_map.shape
                delta_gamma_map = torch.zeros_like(feat_map).to(device)  # [1, C, h, w]
                delta_beta_map = torch.zeros_like(feat_map).to(device)

                selected_indices_tensor = torch.from_numpy(selected_idx).long().to(device)
                delta_gamma_flat = delta_gamma_map.view(1, C, h * w)
                delta_beta_flat = delta_beta_map.view(1, C, h * w)
                delta_gamma_flat[0, :, selected_indices_tensor] = gamma.t()
                delta_beta_flat[0, :, selected_indices_tensor] = beta.t()

                smooth_conv = nn.Conv2d(C, C, kernel_size=3, padding=1, groups=C).to(device)
                with torch.no_grad():
                    # initialize smoothing conv to average kernel
                    weight = torch.zeros_like(smooth_conv.weight)
                    for ch in range(C):
                        weight[ch, 0, :, :] = 1.0 / 9.0
                    smooth_conv.weight.copy_(weight)
                    smooth_conv.bias.zero_()
                delta_gamma_map = smooth_conv(delta_gamma_map)
                delta_beta_map = smooth_conv(delta_beta_map)

                # Apply FiLM (residual style)
                # new_feat = feat_map * (1 + delta_gamma_map) + delta_beta_map
                adapted_feat_map = feat_map * (1.0 + delta_gamma_map) + delta_beta_map
                img_name = os.path.basename(ori_img[0])
                # self.visualize_feature_comparison(feat_map, adapted_feat_map, img_name, 0, "./visual")
                # self.visualize_topk_patch_feature(feat_ori=feat_map, feat_mod=adapted_feat_map, selected_idx=selected_idx,H=H, W=W, save_dir="./visual", img_name=img_name)
                # pred_logit = self.model.forward_from_layer2(adapted_feat_map, x, layer_index=1, text=text)

                # 2. 进行随机判断
                #    random.random() 会生成一个 [0.0, 1.0) 之间的随机浮点数
                # use_retrieval = (random.random() < self.text_retrieval_prob)
                use_retrieval = False
                if use_retrieval:
                    pred_logit, retrived_text = self.model.forward_from_layer2(adapted_feat_map, x, layer_index=1,
                                                                               text_db=self.text_db,
                                                                               position_thresh=self.text_t,
                                                                               topk_pos=self.text_topk,
                                                                               text=None)

                else:
                    pred_logit, _ = self.model.forward_from_layer2(adapted_feat_map, x, layer_index=1,
                                                                   text_db=self.text_db,
                                                                   position_thresh=self.text_t,
                                                                   topk_pos=self.text_topk,
                                                                   text=text)
                # 7) compute bn_loss from AdaBN modules (same as original)
                # self.retrived_text.append(retrived_text)
                # text_output = self.model.text_encoder(text['input_ids'], text['attention_mask'])
                # text_embeds, text_project = text_output['feature'], text_output['project']
                # text = text_embeds[-1]
                # self.original_text.append(text)

                layer_weights = {
                    "layer2": self.weight[0],
                    "layer3": self.weight[1],
                    "layer4": self.weight[2],
                }
                total_loss, total_weight = 0.0, 0.0
                for name, m in self.model.resnet.named_modules():
                    if hasattr(m, "bn_loss"):
                        layer_name = name.split('.')[0]  # 只取 layerX
                        if layer_name in layer_weights:  # 跳过 layer1
                            we = layer_weights[layer_name]
                            total_loss += we * m.bn_loss
                            total_weight += we

                if total_weight > 0:
                    loss = total_loss / total_weight
                else:
                    loss = torch.tensor(0.0, device=device)

                total_loss = loss

                # optimizer step (we assume self.optimizer is configured to update film_mapper and token_proj only)
                self.optimizer.zero_grad()
                total_loss.backward()

                self.optimizer.step()
                self.scheduler.step(total_loss)
                # change BN sample flag as in original
                self.model.change_BN_status(new_sample=False)
                del token_proj, patches, feat_map
                seg_output = torch.sigmoid(pred_logit)
                img_name = os.path.basename(ori_img[0])
                domain = ori_img[0].split('\\')[-3]
                # self.save_prediction_as_mask(seg_output,
                #                              save_path=rf"C:\Users\Administrator\Desktop\第二份工作挑图\prediction_compare\ours\{self.source}\{domain}_{img_name}")
                torch.cuda.empty_cache()
                # 10) metrics
                metrics = calculate_metrics(seg_output.detach().cpu(), y.detach().cpu())
                progress_bar.set_postfix({
                    'bn_loss': f'{loss.item():.4f}',
                    # 'entropy_loss': f'{entropy_loss.item():.4f}',
                    # 'consistency_loss': f'{pseudo_loss.item():.4f}',
                    'dice': f'{metrics[0][0]:.2f}',
                    'selected_patch': f'{nums}',
                })

                for i in range(len(metrics)):
                    assert isinstance(metrics[i], list), "The metrics value is not list type."
                    metrics_test[i] += metrics[i]
            else:
                self.model.eval()
                with torch.no_grad():
                    if self.no_text:
                        pred_logit = self.ori_model(x)
                    else:
                        pred_logit = self.ori_model(x, text)
                seg_output = torch.sigmoid(pred_logit)
                img_name = os.path.basename(ori_img[0])
                domain = ori_img[0].split('\\')[-3]
                self.save_prediction_as_mask(seg_output,
                                             save_path=rf"C:\Users\Administrator\Desktop\第二份工作挑图\prediction_compare\Source\{self.source}\{domain}_{img_name}")
                metrics = calculate_metrics(seg_output.detach().cpu(), y.detach().cpu())
                for i in range(len(metrics)):
                    assert isinstance(metrics[i], list), "The metrics value is not list type."
                    metrics_test[i] += metrics[i]
        test_metrics_y = np.mean(metrics_test, axis=1)
        print_test_metric_mean = {}
        for i in range(len(test_metrics_y)):
            print_test_metric_mean[metric_dict[i]] = test_metrics_y[i]
        print(f"Source {self.source}, target:{self.target}, Test Metrics Mean: ", print_test_metric_mean)
        print(f"{test_metrics_y[0]:.2f}/{test_metrics_y[1]:.2f}/{test_metrics_y[2]:.2f}")
        # visualize_umap(self.original_text, self.retrived_text,
        #                save_path=f"./visual/{self.source}text_feature_distribution_simplified.png",
        #                n_neighbors=15, min_dist=0.1, metric='cosine')
        return print_test_metric_mean["Dice"], print_test_metric_mean["Enhanced_Align"], print_test_metric_mean[
            "Structure_Measure"]




if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # Dataset
    parser.add_argument('--Source_Dataset', type=str, default='ETIS',
                        help='BKAI/ClinicDB/Kvasir-SEG/ETIS')
    parser.add_argument('--Target_Dataset', type=list)

    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--image_size', type=int, default=352)

    # Model
    parser.add_argument('--in_ch', type=int, default=3)
    parser.add_argument('--out_ch', type=int, default=1)

    # Optimizer
    parser.add_argument('--optimizer', type=str, default='AdamW', help='SGD/Adam/AdamW')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.99)  # momentum in SGD
    parser.add_argument('--beta1', type=float, default=0.9)  # beta1 in Adam
    parser.add_argument('--beta2', type=float, default=0.99)  # beta2 in Adam       0.001
    parser.add_argument('--weight_decay', type=float, default=0.0)

    # Training
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--iters', type=int, default=1)

    # Hyperparameters in memory bank, prompt, and warm-up statistics
    parser.add_argument('--memory_size', type=int, default=40)
    parser.add_argument('--neighbor', type=int, default=16)
    parser.add_argument('--prompt_alpha', type=float, default=0.01)
    parser.add_argument('--warm_n', type=int, default=10)

    parser.add_argument('--top_k_patches', type=int, default=256)
    parser.add_argument('--top_m_candidates', type=int, default=32)
    parser.add_argument('--patch_proj_dim', type=int, default=256)
    parser.add_argument('--prompt_dim', type=int, default=32)
    parser.add_argument('--pool_size', type=int, default=50)
    parser.add_argument('--t', type=int, default=0.1)
    parser.add_argument('--topk', type=int, default=1)

    # Path
    parser.add_argument('--path_save_log', type=str, default='./logs')
    parser.add_argument('--model_root', type=str, default=r'H:\zjn\model\POLYP')
    parser.add_argument('--dataset_root', type=str, default=r'H:\zjn\dataset\TTA\Polyp')

    # Cuda (default: the first available device)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--no_text', type=bool, default=False)

    config = parser.parse_args()

    time_now = datetime.datetime.now().__format__("%Y%m%d_%H%M%S_%f")
    log_root = os.path.join(config.path_save_log, 'VPTTA')
    if not os.path.exists(log_root):
        os.makedirs(log_root)
    log_path = os.path.join(log_root, time_now + '.log')
    logger = Logger(log_path, sys.stdout)
    sys.stdout = logger
    global_logger = logger
    if config.no_text:
        # config.model_root = r"H:\zjn\model\polyp_pretrain\PraNet_Res2Net_no_text"
        config.model_root = r"H:\zjn\model\POLYP"
    else:
        config.model_root = r"H:\zjn\model\polyp_pretrain\PraNet_Res2Net"
        # config.model_root = r"H:\zjn\code\TTA\our\Style_TTA_retriva_text\POLYP\snapshots\PraNet_Res2Net_with_text"
    original = ['BKAI', 'CVC-ClinicDB', 'ETIS-LaribPolypDB', 'Kvasir-SEG']

    total_dice = 0.0
    total_enhanced_align = 0.0
    total_structure_measure = 0.0
    for source in original:

        config.Target_Dataset = [d for d in original if d != source]
        config.Source_Dataset = source
        config.topk = 1
        config.t = 0.2
        TTA = VPTTA(config)
        TTA.threshold = 0.9999
        # TTA.text_retrieval_prob = m
        # TTA.weight = w
        # TTA.top_k_patches = top
        dice, ea, sm = TTA.run(True)
        # total_dice += dice
        # print(f"Source {source} Target {target} Dice :{dice}")
        torch.cuda.empty_cache()
        # print(f"Source {source} average Dice :{source_dice/len(target)}")
        total_dice += dice
        total_enhanced_align += ea
        total_structure_measure += sm
    avg_dice = total_dice / len(original)
    avg_enhanced_align = total_enhanced_align / len(original)
    avg_structure_measure = total_structure_measure / len(original)
    print(f"avg metric: {avg_dice:.2f}/{avg_enhanced_align:.2f}/{avg_structure_measure:.2f}")

