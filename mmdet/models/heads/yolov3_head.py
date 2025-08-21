#! /usr/bin/env python
# coding=utf-8
# ================================================================
#
#   Author      : miemie2013
#   Created date: 2020-10-23 09:13:23
#   Description : paddle2.0_ppyolo
#
# ================================================================
import numpy as np
import torch
import torch as T
import torch.nn.functional as F
import copy
import math

from mmdet.models.custom_layers import paddle_yolo_box, CoordConv, Conv2dUnit, SPP, DropBlock
from mmdet.models.matrix_nms import matrix_nms
from mmdet.utils import my_multiclass_nms
import mmdet.models.ncnn_utils as ncnn_utils


def _split_ioup(output, an_num, num_classes):
    """
    Split new output feature map to output, predicted iou
    along channel dimension
    """
    ioup = output[:, :an_num, :, :]
    ioup = T.sigmoid(ioup)

    oriout = output[:, an_num:, :, :]

    return (ioup, oriout)


# sigmoid()函数的反函数。先取倒数再减一，取对数再取相反数。
def _de_sigmoid(x, eps=1e-7):
    # x限制在区间[eps, 1 / eps]内
    x = torch.clamp(x, eps, 1 / eps)

    # 先取倒数再减一
    x = 1.0 / x - 1.0

    # e^(-x)限制在区间[eps, 1 / eps]内
    x = torch.clamp(x, eps, 1 / eps)

    # 取对数再取相反数
    x = -torch.log(x)
    return x

def _de_sigmoid_optimized(x, eps=1e-7):
    # 一次性截断到 [eps, 1 - eps]（避免 log(0) 或 log(1) 的极端情况）
    x = torch.clamp(x, eps, 1.0 - eps)
    # 直接计算 logit(x) = log(x / (1 - x))
    return torch.log(x / (1.0 - x))

def _postprocess_output(ioup, output, an_num, num_classes, iou_aware_factor):
    """
    post process output objectness score
    """
    tensors = []
    stride = output.shape[1] // an_num
    for m in range(an_num):
        tensors.append(output[:, stride * m:stride * m + 4, :, :])
        obj = output[:, stride * m + 4:stride * m + 5, :, :]
        obj = torch.sigmoid(obj)

        ip = ioup[:, m:m + 1, :, :]

        new_obj = torch.pow(obj, (1 - iou_aware_factor)) * torch.pow(ip, iou_aware_factor)
        new_obj = _de_sigmoid(new_obj)   # 置信位未进行sigmoid()激活

        tensors.append(new_obj)

        tensors.append(output[:, stride * m + 5:stride * m + 5 + num_classes, :, :])

    output = torch.cat(tensors, dim=1)

    return output



def get_iou_aware_score(output, an_num, num_classes, iou_aware_factor):
    ioup, output = _split_ioup(output, an_num, num_classes)
    output = _postprocess_output(ioup, output, an_num, num_classes, iou_aware_factor)
    return output




class DetectionBlock(torch.nn.Module):
    def __init__(self,
                 in_c,
                 channel,
                 coord_conv=True,
                 norm_type=None,
                 norm_decay=0.,
                 conv_block_num=2,
                 is_first=False,
                 use_spp=True,
                 drop_block=True,
                 block_size=3,
                 keep_prob=0.9,
                 name=''):
        super(DetectionBlock, self).__init__()
        assert channel % 2 == 0, \
            "channel {} cannot be divided by 2".format(channel)
        self.norm_decay = norm_decay
        self.use_spp = use_spp
        self.coord_conv = coord_conv
        self.is_first = is_first
        self.drop_block = drop_block
        self.block_size = block_size
        self.keep_prob = keep_prob

        self.layers = torch.nn.ModuleList()
        self.tip_layers = torch.nn.ModuleList()
        for j in range(conv_block_num):
            coordConv = CoordConv(coord_conv)
            input_c = in_c + 2 if coord_conv else in_c
            conv_unit1 = Conv2dUnit(input_c, channel, 1, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.{}.0'.format(name, j))
            self.layers.append(coordConv)
            self.layers.append(conv_unit1)
            if self.use_spp and is_first and j == 1:
                spp = SPP()
                conv_unit2 = Conv2dUnit(channel * 4, 512, 1, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.{}.spp.conv'.format(name, j))
                conv_unit3 = Conv2dUnit(512, channel * 2, 3, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.{}.1'.format(name, j))
                self.layers.append(spp)
                self.layers.append(conv_unit2)
                self.layers.append(conv_unit3)
            else:
                conv_unit3 = Conv2dUnit(channel, channel * 2, 3, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.{}.1'.format(name, j))
                self.layers.append(conv_unit3)

            if self.drop_block and j == 0 and not is_first:
                dropBlock = DropBlock(
                    block_size=self.block_size,
                    keep_prob=self.keep_prob)
                self.layers.append(dropBlock)
            in_c = channel * 2

        if self.drop_block and is_first:
            dropBlock = DropBlock(
                block_size=self.block_size,
                keep_prob=self.keep_prob)
            self.layers.append(dropBlock)
        coordConv = CoordConv(coord_conv)
        if conv_block_num == 0:
            input_c = in_c + 2 if coord_conv else in_c
        else:
            input_c = channel * 2 + 2 if coord_conv else channel * 2
        conv_unit = Conv2dUnit(input_c, channel, 1, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.2'.format(name))
        self.layers.append(coordConv)
        self.layers.append(conv_unit)

        coordConv = CoordConv(coord_conv)
        input_c = channel + 2 if coord_conv else channel
        conv_unit = Conv2dUnit(input_c, channel * 2, 3, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name='{}.tip'.format(name))
        self.tip_layers.append(coordConv)
        self.tip_layers.append(conv_unit)

    def forward(self, input):
        conv = input
        for ly in self.layers:
            conv = ly(conv)
        route = conv
        tip = conv
        for ly in self.tip_layers:
            tip = ly(tip)
        return route, tip


class YOLOv3Head2(torch.nn.Module):
    def __init__(self,
                 conv_block_num=2,
                 num_classes=80,
                 anchors=[[10, 13], [16, 30], [33, 23],
                          [30, 61], [62, 45], [59, 119],
                          [116, 90], [156, 198], [373, 326]],
                 anchor_masks=[[6, 7, 8], [3, 4, 5], [0, 1, 2]],
                 norm_type="bn",
                 norm_decay=0.,
                 coord_conv=True,
                 iou_aware=True,
                 iou_aware_factor=0.4,
                 block_size=3,
                 scale_x_y=1.05,
                 spp=True,
                 drop_block=True,
                 keep_prob=0.9,
                 clip_bbox=True,
                 yolo_loss=None,
                 downsample=[32, 16, 8],
                 in_channels=[2048, 1024, 512],
                 nms_cfg=None,
                 focalloss_on_obj=False,
                 prior_prob=0.01,
                 ):
        super(YOLOv3Head2, self).__init__()
        self.conv_block_num = conv_block_num
        self.num_classes = num_classes
        self.norm_type = norm_type
        self.norm_decay = norm_decay
        self.coord_conv = coord_conv
        self.iou_aware = iou_aware
        self.iou_aware_factor = iou_aware_factor
        self.scale_x_y = scale_x_y
        self.use_spp = spp
        self.drop_block = drop_block
        self.keep_prob = keep_prob
        self.clip_bbox = clip_bbox
        self.anchors = anchors
        self.anchor_masks = anchor_masks
        self.block_size = block_size
        self.downsample = downsample
        self.in_channels = in_channels
        self.yolo_loss = yolo_loss
        self.nms_cfg = nms_cfg
        self.focalloss_on_obj = focalloss_on_obj
        self.prior_prob = prior_prob
        self.export_onnx = False

        _anchors = copy.deepcopy(anchors)
        _anchors = np.array(_anchors)
        _anchors = _anchors.astype(np.float32)
        self._anchors = _anchors   # [9, 2]

        self.mask_anchors = []
        for m in anchor_masks:
            temp = []
            for aid in m:
                temp += anchors[aid]
            self.mask_anchors.append(temp)

        self.detection_blocks = torch.nn.ModuleList()
        self.yolo_output_convs = torch.nn.ModuleList()
        self.upsample_layers = torch.nn.ModuleList()
        out_layer_num = len(downsample)
        for i in range(out_layer_num):
            in_c = self.in_channels[i]
            if i > 0:  # perform concat in first 2 detection_block
                in_c = self.in_channels[i] + 512 // (2**i)
            _detection_block = DetectionBlock(
                in_c=in_c,
                channel=64 * (2**out_layer_num) // (2**i),
                coord_conv=self.coord_conv,
                norm_type=norm_type,
                norm_decay=self.norm_decay,
                is_first=i == 0,
                conv_block_num=self.conv_block_num,
                use_spp=self.use_spp,
                drop_block=self.drop_block,
                block_size=self.block_size,
                keep_prob=self.keep_prob,
                name="yolo_block.{}".format(i)
            )
            # out channel number = mask_num * (5 + class_num)
            if self.iou_aware:
                num_filters = len(self.anchor_masks[i]) * (self.num_classes + 6)
            else:
                num_filters = len(self.anchor_masks[i]) * (self.num_classes + 5)
            bias_init = None
            # if self.focalloss_on_obj:
            #     # 设置偏移的初始值使得obj预测概率初始值为self.prior_prob (根据激活函数是sigmoid()时推导出)
            #     bias_init_value = -math.log((1 - self.prior_prob) / self.prior_prob)
            #     bias_init_array = np.zeros((num_filters, ), np.float32)
            #     an_num = len(self.anchor_masks[i])
            #     start = 0
            #     stride = (self.num_classes + 5)
            #     if self.iou_aware:
            #         start = an_num
            #     # 只设置置信位
            #     for o in range(an_num):
            #         bias_init_array[start + o * stride + 4] = bias_init_value
            #     bias_init = fluid.initializer.NumpyArrayInitializer(bias_init_array)
            yolo_output_conv = Conv2dUnit(64 * (2**out_layer_num) // (2**i) * 2, num_filters, 1, stride=1, bias_attr=True, act=None,
                                          bias_init=bias_init, name="yolo_output.{}.conv".format(i))
            self.detection_blocks.append(_detection_block)
            self.yolo_output_convs.append(yolo_output_conv)


            if i < out_layer_num - 1:
                # do not perform upsample in the last detection_block
                conv_unit = Conv2dUnit(64 * (2**out_layer_num) // (2**i), 256 // (2**i), 1, stride=1, norm_type=norm_type, act='leaky', norm_decay=self.norm_decay, name="yolo_transition.{}".format(i))
                # upsample
                upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')
                self.upsample_layers.append(conv_unit)
                self.upsample_layers.append(upsample)

    def _get_outputs(self, body_feats):
        outputs = []

        # get last out_layer_num blocks in reverse order
        out_layer_num = len(self.anchor_masks)
        blocks = body_feats[-1:-out_layer_num - 1:-1]

        route = None
        for i, block in enumerate(blocks):
            if i > 0:  # perform concat in first 2 detection_block
                block = torch.cat([route, block], dim=1)
            route, tip = self.detection_blocks[i](block)
            block_out = self.yolo_output_convs[i](tip)
            outputs.append(block_out)
            if i < out_layer_num - 1:
                route = self.upsample_layers[i*2](route)
                route = self.upsample_layers[i*2+1](route)
        return outputs

    def get_loss(self, input, gt_box, targets):
        """
        Get final loss of network of YOLOv3.

        Args:
            input (list): List of Variables, output of backbone stages
            gt_box (Variable): The ground-truth boudding boxes.
            targets ([Variables]): List of Variables, the targets for yolo
                                   loss calculatation.

        Returns:
            loss (Variable): The loss Variable of YOLOv3 network.

        """

        # outputs里为大中小感受野的输出
        outputs = self._get_outputs(input)

        return self.yolo_loss(outputs, gt_box, targets,
                              self.anchors, self.anchor_masks,
                              self.mask_anchors, self.num_classes)

    def get_prediction(self, body_feats, im_size):
        """
        Get prediction result of YOLOv3 network

        Args:
            input (list): List of Variables, output of backbone stages
            im_size (Variable): Variable of size([h, w]) of each image

        Returns:
            pred (Variable): shape = [bs, keep_top_k, 6]

        """
        # outputs里为大中小感受野的输出
        outputs = self._get_outputs(body_feats)

        boxes = []
        scores = []
        for i, output in enumerate(outputs):
            if self.iou_aware:
                output = get_iou_aware_score(output,
                                             len(self.anchor_masks[i]),
                                             self.num_classes,
                                             self.iou_aware_factor)
            box, score = paddle_yolo_box(output, self._anchors[self.anchor_masks[i]], self.downsample[i],
                                         self.num_classes, self.scale_x_y, im_size, self.clip_bbox,
                                         conf_thresh=self.nms_cfg['score_threshold'])
            boxes.append(box)
            scores.append(score)
        yolo_boxes = torch.cat(boxes, 1)     # [N, A,  4]
        yolo_scores = torch.cat(scores, 1)   # [N, A, 80]
        if self.export_onnx:
            decode_output = torch.cat([yolo_boxes, yolo_scores], 2)   # [N, A, 4+80]
            return decode_output

        # nms
        preds = []
        nms_cfg = copy.deepcopy(self.nms_cfg)
        nms_type = nms_cfg.pop('nms_type')
        batch_size = yolo_boxes.shape[0]
        if nms_type == 'matrix_nms':
            for i in range(batch_size):
                pred = matrix_nms(yolo_boxes[i, :, :], yolo_scores[i, :, :], **nms_cfg)
                preds.append(pred)
        # elif nms_type == 'multiclass_nms':
        #     for i in range(batch_size):
        #         pred = fluid.layers.multiclass_nms(yolo_boxes[i:i+1, :, :], yolo_scores[i:i+1, :, :], background_label=-1, **nms_cfg)
        #         preds.append(pred)
        return preds

class YOLOv3Head(torch.nn.Module):
    def __init__(self,
                 in_channels=[1024, 512, 256],
                 anchors=[[10, 13], [16, 30], [33, 23], [30, 61], [62, 45],
                          [59, 119], [116, 90], [156, 198], [373, 326]],
                 anchor_masks=[[6, 7, 8], [3, 4, 5], [0, 1, 2]],
                 downsample=[32, 16, 8],
                 scale_x_y=1.05,
                 clip_bbox=True,
                 num_classes=80,
                 loss='YOLOv3Loss',
                 iou_aware=False,
                 iou_aware_factor=0.4,
                 nms_cfg=None,
                 data_format='NCHW'):
        """
        Head for YOLOv3 network

        Args:
            num_classes (int): number of foreground classes
            anchors (list): anchors
            anchor_masks (list): anchor masks
            loss (object): YOLOv3Loss instance
            iou_aware (bool): whether to use iou_aware
            iou_aware_factor (float): iou aware factor
            data_format (str): data format, NCHW or NHWC
        """
        super(YOLOv3Head, self).__init__()
        assert len(in_channels) > 0, "in_channels length should > 0"
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.loss = loss

        self.iou_aware = iou_aware
        self.iou_aware_factor = iou_aware_factor
        # print(anchors)
        # [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45], [59, 119], [116, 90], [156, 198], [373, 326]]
        # print(len(anchors)) 9
        self.no = num_classes + 6  # number of outputs per anchor
        self.nl = len(anchor_masks)  # number of detection layers
        self.na = 3 # number of anchors
        self.grid = [torch.empty(0) for _ in range(self.nl)]  # init grid
        self.anchor_grid = [torch.empty(0) for _ in range(self.nl)]  # init anchor grid
        # self.register_buffer('anchors', torch.tensor(anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)

        self.parse_anchor(anchors, anchor_masks)
        # [[[116, 90], [156, 198], [373, 326]], [[30, 61], [62, 45], [59, 119]], [[10, 13], [16, 30], [33, 23]]]
        # print(self.tmp_anchors)
        self.num_outputs = len(self.anchors)
        self.data_format = data_format
        self.nms_cfg = nms_cfg
        self.export_onnx = False

        self.anchor_masks = anchor_masks
        self.downsample = downsample
        self.scale_x_y = scale_x_y
        self.clip_bbox = clip_bbox
        _anchors = copy.deepcopy(anchors)
        _anchors = np.array(_anchors)
        _anchors = _anchors.astype(np.float32)
        self._anchors = _anchors   # [9, 2]

        self.yolo_outputs = []
        for i in range(len(self.tmp_anchors)):
            if self.iou_aware:
                num_filters = len(self.tmp_anchors[i]) * (self.num_classes + 6)
            else:
                num_filters = len(self.tmp_anchors[i]) * (self.num_classes + 5)
                # print(num_filters, len(self.tmp_anchors[i]))
            name = 'yolo_output_{}'.format(i)
            yolo_output = torch.nn.Conv2d(
                in_channels=self.in_channels[i],
                out_channels=num_filters,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True)
            yolo_output.skip_quant = True
            self.add_module(name, yolo_output)
            self.yolo_outputs.append(yolo_output)

    def parse_anchor(self, anchors, anchor_masks):
        self.tmp_anchors = [[anchors[i] for i in mask] for mask in anchor_masks]
        self.register_buffer('anchors', torch.tensor(self.tmp_anchors).float().view(self.nl, -1, 2))  # shape(nl,na,2)
        self.mask_anchors = []
        anchor_num = len(anchors)
        for masks in anchor_masks:
            self.mask_anchors.append([])
            for mask in masks:
                assert mask < anchor_num, "anchor mask index overflow"
                self.mask_anchors[-1].extend(anchors[mask])

    def get_loss(self, feats, gt_bbox, targets):
        assert len(feats) == len(self.tmp_anchors)
        yolo_outputs = []
        for i, feat in enumerate(feats):
            yolo_output = self.yolo_outputs[i](feat)
            if self.data_format == 'NHWC':
                yolo_output = yolo_output.permute(0, 3, 1, 2)
            yolo_outputs.append(yolo_output)
        return self.loss(yolo_outputs, gt_bbox, targets, self.tmp_anchors)

    def _make_grid(self, nx=20, ny=20, i=0, torch_1_10=True):
        d = self.anchors[i].device
        t = self.anchors[i].dtype
        shape = 1, self.na, ny, nx, 2  # grid shape
        y, x = torch.arange(ny, device=d, dtype=t), torch.arange(nx, device=d, dtype=t)
        yv, xv = torch.meshgrid(y, x, indexing='ij') if torch_1_10 else torch.meshgrid(y, x)  # torch>=0.7 compatibility
        grid = torch.stack((xv, yv), 2).expand(shape)  - (self.scale_x_y - 1.0) * 0.5 # add grid offset
        anchor_grid = (self.anchors[i]).view((1, self.na, 1, 1, 2)).expand(shape)
        return grid, anchor_grid

    def forward(self, feats, im_size=None, gt_bbox=None, targets=None):
        '''
        获得损失（训练）、推理 都要放在forward()中进行，否则DDP会计算错误结果。
        '''
        boxes = []
        scores = []

        z = [] 
        if self.training:
            return self.get_loss(feats, gt_bbox, targets)
        else:
            assert len(feats) == len(self.tmp_anchors)
            for i, feat in enumerate(feats):
                yolo_output = self.yolo_outputs[i](feat)
                
                # convert onnx
                # _________________________________________________________________________________________________
                bs, c, ny, nx = yolo_output.shape
                # print("-----------------------")
                if self.iou_aware:
                    ioup, x = torch.split(yolo_output, [self.na, int(c - self.na)], dim=1)
                    x = x.view(int(bs), self.na, 85, int(ny), int(nx)).permute(0, 1, 3, 4, 2).contiguous()
                    xy, wh, obj, cls = torch.split(x, [2, 2, 1, self.num_classes], dim=-1)
                    # 计算调整后的置信度
                    iou_p = torch.sigmoid(ioup).view(int(bs), self.na, int(ny), int(nx), 1)
                    obj = torch.sigmoid(obj)
                    obj = (obj**(1 - self.iou_aware_factor)) * (iou_p**self.iou_aware_factor)
                else:
                    x = yolo_output.view(int(bs), self.na, 85, int(ny), int(nx)).permute(0, 1, 3, 4, 2).contiguous()
                    xy, wh, obj, cls = x.split((2, 2, 1, self.num_classes), 4)
                    obj = torch.sigmoid(obj)
                    
                # y_t = torch.cat([xy, wh, obj, cls], dim=-1)
                # box, score = paddle_yolo_box(y_t, self._anchors[self.anchor_masks[i]], self.downsample[i],
                #                              self.num_classes, self.scale_x_y, im_size, self.clip_bbox,
                #                              conf_thresh=self.nms_cfg['score_threshold'])
                

                self.grid[i], self.anchor_grid[i] = self._make_grid(int(nx), int(ny), i)
                pred_xy = (self.scale_x_y * xy.sigmoid() + self.grid[i]) * self.downsample[i]
                pred_wh = (torch.exp(wh) * self.anchor_grid[i])
                
                pred_xyxy = torch.cat([
                    pred_xy - pred_wh / 2,  # 左上角
                    pred_xy + pred_wh / 2   # 右下角
                ], dim=-1)

                # 计算得分
                pred_scores = obj * cls.sigmoid()      # [1,3,40,40,80]

                # 调整维度顺序并展平 [1,4800,4]和[1,4800,80]
                pred_xyxy = pred_xyxy.reshape(int(bs), -1, 4)
                pred_scores = pred_scores.reshape(int(bs), -1, self.num_classes)
                z.append(torch.cat((pred_xyxy, pred_scores), -1))

                _im_size_h = im_size[:, 0:1]
                _im_size_w = im_size[:, 1:2]
                _im_size = T.cat([_im_size_w, _im_size_h], 1)
                _im_size = _im_size.unsqueeze(1)
                _im_size = _im_size.repeat((1, pred_xyxy.shape[1], 1))
                pred_x0y0 = pred_xyxy[:, :, 0:2] / nx / self.downsample[i] * _im_size
                pred_x1y1 = pred_xyxy[:, :, 2:4] / ny / self.downsample[i] * _im_size
                if self.clip_bbox:
                    x0 = pred_x0y0[:, :, 0:1]
                    y0 = pred_x0y0[:, :, 1:2]
                    x1 = pred_x1y1[:, :, 0:1]
                    y1 = pred_x1y1[:, :, 1:2]
                    x0 = torch.where(x0 < 0, x0 * 0, x0)
                    y0 = torch.where(y0 < 0, y0 * 0, y0)
                    x1 = torch.where(x1 > _im_size[:, :, 0:1], _im_size[:, :, 0:1], x1)
                    y1 = torch.where(y1 > _im_size[:, :, 1:2], _im_size[:, :, 1:2], y1)
                    pred_xyxy = T.cat([x0, y0, x1, y1], -1)
                else:
                    pred_xyxy = T.cat([pred_x0y0, pred_x1y1], -1)
                boxes.append(pred_xyxy)
                scores.append(pred_scores)

                # -----------------------------------------------------------------
                # boxes.append(box)
                # scores.append(score)
                # -----------------------------------------------------------------
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            if self.export_onnx:
                return torch.cat(z, 1)
            yolo_boxes = torch.cat(boxes, 1)  # [N, A,  4]
            yolo_scores = torch.cat(scores, 1)  # [N, A, 80]
            
            # nms
            preds = []
            nms_cfg = copy.deepcopy(self.nms_cfg)
            nms_type = nms_cfg.pop('nms_type')
            batch_size = yolo_boxes.shape[0]
            if nms_type == 'matrix_nms':
                for i in range(batch_size):
                    pred = matrix_nms(yolo_boxes[i, :, :], yolo_scores[i, :, :], **nms_cfg)
                    preds.append(pred)
            elif nms_type == 'multiclass_nms':
                preds = my_multiclass_nms(yolo_boxes, yolo_scores, **nms_cfg)
            print(preds[0].shape)
            return preds

    def export_ncnn(self, ncnn_data, bottom_names, im_scale):
        assert len(bottom_names) == len(self.anchors)
        yolo_outputs = []
        for i, feat in enumerate(bottom_names):
            feat = [feat, ]
            yolo_output = ncnn_utils.conv2d(ncnn_data, feat, self.yolo_outputs[i])  # [N, 258, h, w]
            yolo_outputs.append(yolo_output[0])
        # yolo_outputs里为大中小感受野的输出
        nms_cfg = copy.deepcopy(self.nms_cfg)
        nms_type = nms_cfg.pop('nms_type')
        out = ncnn_utils.PPYOLODecodeMatrixNMS(ncnn_data, yolo_outputs + im_scale, self.num_classes, self._anchors, self.anchor_masks,
                                               self.downsample, self.scale_x_y, self.iou_aware_factor,
                                               anchor_per_stride=len(self.anchor_masks[0]), **nms_cfg)
        return out




