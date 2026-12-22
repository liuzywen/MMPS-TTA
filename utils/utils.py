import torch
import numpy as np
from thop import profile
from thop import clever_format
# import ramps
import umap
import matplotlib.pyplot as plt
def visualize_umap(original_feats, retrieved_feats, save_path, n_neighbors=15, min_dist=0.1, metric='cosine'):
    """
    使用 UMAP 降维并可视化两组文本特征分布。
    """
    original_feats = [t.cpu().numpy() for t in original_feats]
    retrieved_feats = [t.cpu().numpy() for t in retrieved_feats]
    import numpy as np
    original_feats = [f.reshape(-1) for f in original_feats]
    retrieved_feats = [f.reshape(-1) for f in retrieved_feats]
    features = np.concatenate([original_feats, retrieved_feats], axis=0)
    labels = np.concatenate([
        np.zeros(len(original_feats)),  # 0 = 原始文本
        np.ones(len(retrieved_feats))   # 1 = 检索文本
    ])

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=42)
    embedding = reducer.fit_transform(features)  # [N_total, 2]

    plt.figure(figsize=(7, 6))
    plt.scatter(
        embedding[labels==0, 0], embedding[labels==0, 1],
        c='blue', alpha=0.6, s=20, label='Original Text Features'
    )
    plt.scatter(
        embedding[labels==1, 0], embedding[labels==1, 1],
        c='red', alpha=0.6, s=20, label='Retrieved Text Features'
    )
    plt.legend()
    plt.title("UMAP Visualization of Text Feature Distributions", fontsize=13)
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.grid(alpha=0.3)
    plt.savefig(save_path, dpi=300)
    # plt.show()
def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    current = np.clip(current, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))

class consistency_weight(object):
    """
    ramp_types = ['sigmoid_rampup', 'linear_rampup', 'cosine_rampup', 'log_rampup', 'exp_rampup']
    """
    def __init__(self, final_w, iters_per_epoch, rampup_starts=0, rampup_ends=7, ramp_type='sigmoid_rampup'):
        self.final_w = final_w
        self.iters_per_epoch = iters_per_epoch
        self.rampup_starts = rampup_starts * iters_per_epoch
        self.rampup_ends = rampup_ends * iters_per_epoch
        self.rampup_length = (self.rampup_ends - self.rampup_starts)
        # self.rampup_func = getattr(ramps, ramp_type)
        self.rampup_func = sigmoid_rampup
        self.current_rampup = 0

    def __call__(self, epoch, curr_iter):
        cur_total_iter = self.iters_per_epoch * epoch + curr_iter
        if cur_total_iter < self.rampup_starts:
            return 0
        self.current_rampup = self.rampup_func(cur_total_iter - self.rampup_starts, self.rampup_length)
        return self.final_w * self.current_rampup

def clip_gradient(optimizer, grad_clip):
    """
    For calibrating misalignment gradient via cliping gradient technique
    :param optimizer:
    :param grad_clip:
    :return:
    """
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay


class AvgMeter(object):
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)

    def show(self):
        return torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):]))


def CalParams(model, input_tensor):
    """
    Usage:
        Calculate Params and FLOPs via [THOP](https://github.com/Lyken17/pytorch-OpCounter)
    Necessarity:
        from thop import profile
        from thop import clever_format
    :param model:
    :param input_tensor:
    :return:
    """
    flops, params = profile(model, inputs=(input_tensor,))
    flops, params = clever_format([flops, params], "%.3f")
    print('[Statistics Information]\nFLOPs: {}\nParams: {}'.format(flops, params))