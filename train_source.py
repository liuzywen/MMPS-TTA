import torch
from torch.autograd import Variable
import os
import argparse
import numpy as np
from torchnet import meter
from datetime import datetime
from networks.PraNet_Res2Net import PraNet
from networks.PraNet_Res2Net_no_text import PraNet_no_text
# from utils.dataloader import get_loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter
# from dataloaders.My_Polyp_dataset import Polpy_dataset
from utils.metrics import calculate_metrics
from dataloaders.POLYP_dataloader import POLYP_dataset
import torch.nn.functional as F
from torch.utils.data import DataLoader

def structure_loss(pred, mask):
    weit = 1 + 5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit*wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask)*weit).sum(dim=(2, 3))
    union = ((pred + mask)*weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1)/(union - inter+1)
    return (wbce + wiou).mean()


# def train(train_loader, test_loader, model, optimizer, epoch, source):
#     global best_dice
#

# def test(train_loader, model):
#     model.eval()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--with_text', type=bool,
                        default=True, help='weather with text')
    parser.add_argument('--epoch', type=int,
                        default=20, help='epoch number')
    parser.add_argument('--lr', type=float,
                        default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int,
                        default=8, help='training batch size')
    parser.add_argument('--trainsize', type=int,
                        default=352, help='training dataset size')
    parser.add_argument('--clip', type=float,
                        default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float,
                        default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int,
                        default=50, help='every n epochs decay learning rate')
    parser.add_argument('--train_path', type=str,
                        default='./data/TrainDataset', help='path to train dataset')
    parser.add_argument('--train_save', type=str,
                        default='PraNet_Res2Net_no_text',)
    opt = parser.parse_args()

    # ---- build models ----
    # torch.cuda.set_device(0)  # set your gpu device
    if opt.with_text:
        opt.train_save = 'PraNet_Res2Net_with_text'
        model = PraNet(train_source=True).cuda()
    else:
        opt.train_save = 'PraNet_Res2Net_no_text'
        model = PraNet_no_text(train_source=True).cuda()

    # ---- flops and params ----
    # from utils.utils import CalParams
    # x = torch.randn(1, 3, 352, 352).cuda()
    # CalParams(lib, x)

    params = model.parameters()
    optimizer = torch.optim.Adam(params, opt.lr)

    root_path = r"H:\zjn\dataset\TTA\Polyp"
    dataset_name = ["Kvasir-SEG", "CVC-ClinicDB", "BKAI", "ETIS-LaribPolypDB"]
    best_dice = []
    for i in range(len(dataset_name)):
        source= dataset_name[i]
        target = dataset_name[:i] + dataset_name[i + 1:]
        # if source != "Kvasir-SEG":
        #     continue
        train_dataset = POLYP_dataset(root=root_path, split="train", domain=source,
                           target_size=352)
        train_loader = DataLoader(dataset=train_dataset,
                                batch_size=opt.batchsize,
                                drop_last=False,
                                # collate_fn=collate_fn_wo_transform,
                                num_workers=0)
        test_dataset = POLYP_dataset(root=root_path, split="test", domain=source,
                                      target_size=352)
        test_loader = DataLoader(dataset=test_dataset,
                                  batch_size=1,
                                  drop_last=False,
                                  # collate_fn=collate_fn_wo_transform,
                                  num_workers=0)
        # train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize)
        total_step = len(train_loader)

        print("#"*20, f"Start Training On {source}, total {train_dataset.len} samples", "#"*20)
        best_loss, best_epoch = np.inf, 0
        loss_meter = meter.AverageValueMeter()
        for epoch in range(1, opt.epoch):
            adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
            model.train()
            loss_meter.reset()
            # ---- multi-scale training ----
            size_rates = [0.75, 1, 1.25]
            loss_record2, loss_record3, loss_record4, loss_record5 = AvgMeter(), AvgMeter(), AvgMeter(), AvgMeter()
            for i, pack in enumerate(train_loader, start=1):
                for rate in size_rates:
                    optimizer.zero_grad()
                    # ---- data prepare ----
                    images, gts, text = pack
                    images = Variable(images).cuda()
                    gts = Variable(gts).cuda()
                    # ---- rescale ----
                    trainsize = int(round(opt.trainsize * rate / 32) * 32)
                    if rate != 1:
                        images = F.upsample(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                        gts = F.upsample(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                    # ---- forward ----
                    if opt.with_text:
                        lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = model(images, text)
                    else:
                        lateral_map_5, lateral_map_4, lateral_map_3, lateral_map_2 = model(images)
                    # ---- loss function ----
                    loss5 = structure_loss(lateral_map_5, gts)
                    loss4 = structure_loss(lateral_map_4, gts)
                    loss3 = structure_loss(lateral_map_3, gts)
                    loss2 = structure_loss(lateral_map_2, gts)
                    loss = loss2 + loss3 + loss4 + loss5  # TODO: try different weights for loss
                    loss_meter.add(loss.item())
                    # ---- backward ----
                    loss.backward()
                    clip_gradient(optimizer, opt.clip)
                    optimizer.step()
                    # ---- recording loss ----
                    if rate == 1:
                        loss_record2.update(loss2.data, opt.batchsize)
                        loss_record3.update(loss3.data, opt.batchsize)
                        loss_record4.update(loss4.data, opt.batchsize)
                        loss_record5.update(loss5.data, opt.batchsize)
                # ---- train visualization ----
                if i % 20 == 0 or i == total_step:
                    print('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], '
                          '[lateral-2: {:.4f}, lateral-3: {:0.4f}, lateral-4: {:0.4f}, lateral-5: {:0.4f}]'.
                          format(datetime.now(), epoch, opt.epoch, i, total_step,
                                 loss_record2.show(), loss_record3.show(), loss_record4.show(), loss_record5.show()))
            # metrics_test = [[], [], []]
            # metric_dict = ['Dice', 'Enhanced_Align', 'Structure_Measure']
            # for i, pack in enumerate(test_loader, start=1):
            #     model.eval()
            #     images, gts, text = pack
            #     images = images.cuda()
            #
            #     res5, res4, res3, res2 = model(images, text)
            #     res = res2.sigmoid()
            #     metrics = calculate_metrics(res.detach().cpu(), gts.detach().cpu())
            #     for i in range(len(metrics)):
            #         assert isinstance(metrics[i], list), "The metrics value is not list type."
            #         metrics_test[i] += metrics[i]
            # test_metrics_y = np.mean(metrics_test, axis=1)
            # print_test_metric_mean = {}
            # for i in range(len(test_metrics_y)):
            #     print_test_metric_mean[metric_dict[i]] = test_metrics_y[i]
            # print("Test Metrics Mean: ", print_test_metric_mean)
            print("Train ———— Total Loss:{:.8f}".format(loss_meter.value()[0]))
            save_path = 'snapshots/{}/'.format(opt.train_save)
            os.makedirs(save_path, exist_ok=True)
            if loss_meter.value()[0] < best_loss:
                torch.save(model.state_dict(), save_path + f'PraNet-{source}.pth')
                print('[Saving Snapshot:]', save_path + f'PraNet-{source}.pth')
                best_loss = loss_meter.value()[0]
                best_epoch = epoch
        print(f"On {source} best Dice: {best_loss}")
