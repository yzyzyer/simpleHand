
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import Tensor
import timm
from timm.models.layers import DropPath, Mlp
import hiera

from models.modules import MeshHead, AttentionBlock, IdentityBlock, SepConvBlock
from models.losses import mesh_to_joints
from models.losses import l1_loss


class HandNet(nn.Module):
    def __init__(self, cfg, pretrained=None):
        super().__init__()
        self.cfg = cfg
        model_cfg = cfg["MODEL"]
        backbone_cfg = model_cfg["BACKBONE"]

        self.loss_cfg = model_cfg["LOSSES"]

        if pretrained is None:
            pretrained=backbone_cfg['pretrain']            

        if "hiera" in backbone_cfg['model_name']:
            self.backbone = hiera.__dict__[backbone_cfg['model_name']](pretrained=True, checkpoint="mae_in1k",  drop_path_rate=backbone_cfg['drop_path_rate'])
            self.is_hiera = True
        else:
            print(f'[HandNet] 使用 backbone: {backbone_cfg["model_name"]}, pretrained={pretrained}')
            self.backbone = timm.create_model(backbone_cfg['model_name'], pretrained=pretrained, drop_path_rate=backbone_cfg['drop_path_rate'])
            self.is_hiera = False
            
        self.avg_pool = nn.AvgPool2d((7, 7), 1)            
        #self.avg_pool = nn.AdaptiveAvgPool2d((1,1))

        uv_cfg = model_cfg['UV_HEAD']
        depth_cfg = model_cfg['DEPTH_HEAD']

        self.keypoints_2d_head = nn.Linear(uv_cfg['in_features'], uv_cfg['out_features'])
        # self.depth_head = nn.Linear(depth_cfg['in_features'], depth_cfg['out_features'])
        
        mesh_head_cfg = model_cfg["MESH_HEAD"].copy()
        
        block_types_name = mesh_head_cfg['block_types']
        block_types = []
        block_map = {
            "attention": AttentionBlock,
            "identity": IdentityBlock,
            "conv": SepConvBlock,
        }
        
        for name in block_types_name:
            block_types.append(block_map[name])
        mesh_head_cfg['block_types'] = block_types
        
        self.mesh_head = MeshHead(**mesh_head_cfg)        
        


    def infer(self, image):
        if self.is_hiera:
            x, intermediates = self.backbone(image, return_intermediates=True)
            features = intermediates[-1]
            features = features.permute(0, 3, 1, 2).contiguous()
        else:
            features = self.backbone.forward_features(image)
        
        global_feature = self.avg_pool(features).squeeze(-1).squeeze(-1)
        uv = self.keypoints_2d_head(global_feature)     
        # depth = self.depth_head(global_feature)
        
        vertices = self.mesh_head(features, uv)
        joints = mesh_to_joints(vertices)

        return {
            "uv": uv,
            # "root_depth": depth,
            "joints": joints,
            "vertices": vertices,            
        }


    def forward(self, image, target=None):
        """get training loss

        Args:
            inputs (dict): {
                'img': (B, 1, H, W), 
                "uv": [B, 21, 2],
                "xyz": [B,  21, 3],
                "hand_uv_valid": [B, 21],
                "gamma": [B, 1],    

                "vertices": [B, 778, 3],
                "xyz_valid": [B,  21],
                "verts_valid": [B, 1],
                "hand_valid": [B, 1],
            }     
        """
        # ImageNet normalisation — matches FastViT/timm pretrained weights.
        # Previous: image / 255 - 0.5  (range [-0.5, +0.5], wrong for pretrained backbone)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32,
                             device=image.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32,
                             device=image.device).view(1, 3, 1, 1)
        image = (image / 255.0 - mean) / std
        # image = image / 255.0 - 0.5
        output_dict = self.infer(image)
        if self.training:
            assert target is not None
            loss_dict = self._cal_single_hand_losses(output_dict, target)
            return loss_dict

        return output_dict


    def _cal_single_hand_losses(self, pred_hand_dict, gt_hand_dict):
        """get training loss

        Args:
            pred_hand_dict (dict): {
                'uv': [B, 21, 2],
                'root_depth': [B, 1],
                'joints': [B, 21, 3],
                # 'vertices': [B, 778, 2],
            },
            gt_hand_dict (dict): {
                'uv': [B, 21, 2],
                'xyz': [B, 21, 3],
                'gamma': [B, 1],
                'uv_valid': [B, 21],
                # 'vertices': [B, 778, 3],
                # 'xyz_valid': [B, 21],
                # 'verts_valid': [B, 1],
            },            

        """
        uv_pred = pred_hand_dict['uv']
        # root_depth_pred = pred_hand_dict['root_depth']
        joints_pred = pred_hand_dict["joints"]
        vertices_pred = pred_hand_dict['vertices']


        uv_pred = uv_pred.reshape(-1, 21, 2).contiguous()
        joints_pred = joints_pred.reshape(-1, 21, 3).contiguous()
        # root_depth_pred = root_depth_pred.reshape(-1, 1).contiguous()

        uv_gt = gt_hand_dict['uv']
        joints_gt = gt_hand_dict['xyz']
        # root_depth_gt = gt_hand_dict['gamma'].reshape(-1, 1).contiguous()
        hand_uv_valid = gt_hand_dict['uv_valid']
        hand_xyz_valid = gt_hand_dict['xyz_valid'] # N, 1
        vertices_gt = gt_hand_dict['vertices']

        uv_loss = l1_loss(uv_pred, uv_gt, hand_uv_valid)
        joints_loss = l1_loss(joints_pred, joints_gt, valid=hand_xyz_valid)
        vertices_loss = l1_loss(vertices_pred, vertices_gt, valid=hand_xyz_valid)


        # root_depth_loss = (torch.abs(root_depth_pred- root_depth_gt)).mean()
        # root_depth_loss = root_depth_loss.mean()


        loss_dict = {
            "uv_loss": uv_loss * self.loss_cfg["UV_LOSS_WEIGHT"],
            "joints_loss": joints_loss * self.loss_cfg["JOINTS_LOSS_WEIGHT"],
            # "root_depth_loss": root_depth_loss * self.loss_cfg["DEPTH_LOSS_WEIGHT"],
            "vertices_loss": vertices_loss * self.loss_cfg["VERTICES_LOSS_WEIGHT"],            
        }

        total_loss = 0
        for k in loss_dict:
            total_loss += loss_dict[k]

        loss_dict['total_loss'] = total_loss
        
        return loss_dict


# import matplotlib.pyplot as plt
# import cv2
# from PIL import Image
# import os

# def save_backbone_features(net, input_img_tensor, save_path="feature_vis.png"):
#     """
#     将特征可视化结果保存为图片文件
#     """
#     net.eval()
#     with torch.no_grad():
#         _ = net(input_img_tensor)
    
#     # 1. 获取捕获的特征 [1, 1216, 7, 7]
#     if not hasattr(net, 'last_captured_features'):
#         print("错误：未找到捕获的特征，请确保已修改 infer() 方法")
#         return
    
#     feat = net.last_captured_features
    
#     # 2. 还原输入图像 (反归一化)
#     img_show = input_img_tensor[0].permute(1, 2, 0).cpu().numpy()
#     img_show = (img_show + 0.5) * 255
#     img_show = np.clip(img_show, 0, 255).astype(np.uint8)
    
#     # 3. 处理特征图
#     heatmap = torch.mean(feat[0], dim=0).cpu().numpy()
#     heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
#     # 4. 放大并生成伪彩色图
#     heatmap_resized = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)
#     heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
#     heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
#     # 5. 融合叠加
#     overlay = cv2.addWeighted(img_show, 0.6, heatmap_color, 0.4, 0)
    
#     # 6. 绘图并保存
#     plt.figure(figsize=(6,6))
    
#     plt.imshow(heatmap_resized, cmap='jet')
#     plt.axis('off')
    
#     # 保存文件
#     plt.savefig(save_path, bbox_inches='tight', dpi=150)
#     plt.close() # 释放内存
#     print(f"可视化结果已保存至: {os.path.abspath(save_path)}")

if __name__ == "__main__":
    import pickle
    import numpy as np
    from cfg import _CONFIG




    # print('test forward')
    # x = np.random.uniform(0, 255, (1, 3, 224, 224)).astype(np.float32)
    # x = Tensor(x)

    # print(x.shape)

    # model = timm.create_model("convnext_tiny", pretrained=True)
    # print(model)

    # out = model.forward_features(x)
    # print(out.shape)

    net = HandNet(_CONFIG)
    net.eval()

    img_dir = "../AGRoL-hand/dexycb/20200709-subject-01/20200709_141754/839512060362/color_000012.jpg"
    img = cv2.imread(img_dir)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img_tensor = torch.from_numpy(img).permute(2, 0, 1)
    img_tensor = img_tensor.unsqueeze(0)
    save_dir = "./vis0302"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, "3.png")
    save_backbone_features(net, img_tensor, save_path)
    # print(net)

    # print("get losses")


    # path = 'batch_data.pkl'
    # with open(path, 'rb') as f:
    #     batch_data = pickle.load(f)
    #     for k in batch_data:
    #         batch_data[k] = Tensor(batch_data[k]).float()
    #         print(k, batch_data[k].shape, batch_data[k].max(), batch_data[k].min())

    # losses_dict = net(batch_data['img'],batch_data)
    # for key in losses_dict:
    #     print(key, losses_dict[key].item())


    # loss = losses_dict['total_loss']
    # loss.backward()
