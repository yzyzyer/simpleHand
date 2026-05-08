import argparse
import os
import subprocess
import time
from loguru import logger
import numpy as np

import torch
import torch.distributed as dist
import torch.functional as F
from torch.cuda.amp.grad_scaler import GradScaler
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

import random
import warnings
warnings.filterwarnings("ignore", category=ResourceWarning)

from hand_net import HandNet
from cfg import _CONFIG
from dataset import build_train_loader
from utils import GPUMemoryMonitor, get_log_model_dir

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm
from eval_datataset import HandMeshEvalDataset
from infer_to_json import EvalUtil, calculate_fscore, align_w_scale

def get_learning_rate(epoch, step, base_lr, minibatch_per_epoch, warmup_epoch, stop_epoch):
    final_lr = 0.0
    warmup_iter = int(minibatch_per_epoch * warmup_epoch)
    warmup_lr_schedule = np.linspace(0, base_lr, warmup_iter)
    decay_iter = minibatch_per_epoch * (stop_epoch - warmup_epoch)
    if epoch < warmup_epoch:
        cur_lr = warmup_lr_schedule[step + epoch*minibatch_per_epoch]
    else:
        if epoch > stop_epoch // 1.2:
            return base_lr / 10.0
        return base_lr
    return cur_lr

class Trainer:
    def __init__(self, cfg, args):
        self.cfg = cfg
        self.args = args
        self.log_model_dir = get_log_model_dir(cfg['NAME'])


        ngpus_per_node = torch.cuda.device_count()

        global_world_size = 1 * ngpus_per_node

        self.args.world_size = global_world_size
        self.args.gpu = int(os.environ.get('LOCAL_RANK', 0))
        self.args.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.args.rank = self.args.local_rank
        
        self.rank = self.args.rank
        self.local_rank = self.args.local_rank

        self.best_loss = float('inf')

    def set_random_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 

    def train(self):
        print("🚀 Starting training loop...")
        self.before_train()
        try:
            self.train_in_epoch()
        except Exception:
            raise
        finally:
            self.after_train()

    def after_train(self):
        pass

    def before_train(self):
        logger.info(f"init group {self.rank}")
        if self.rank == 0:
            logger.add("./train_log/out.log", backtrace=True, diagnose=True)   
        self.set_random_seed(self.rank)
        self.max_epoch = self.cfg["TRAIN"]["MAX_EPOCH"]
        self.warmup_epoch =  self.cfg["TRAIN"]["WARMUP_EPOCH"]
        self.base_lr = self.cfg["TRAIN"]["BASE_LR"]
        self.weight_decay = self.cfg["TRAIN"]["WEIGHT_DECAY"]
        self.dump_epoch_interval = self.cfg["TRAIN"]["DUMP_EPOCH_INTERVAL"]

        args = self.args

        if args.local_rank != -1:
            args.distributed = True
            torch.cuda.set_device(args.local_rank)
            args.dist_backend = 'nccl'
            print('| distributed init world_size {}, (rank {}): , gpu {}'.format(
                args.world_size, args.rank, args.local_rank), flush=True)
            dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                    world_size=args.world_size, rank=args.rank)            

            dist.barrier()

        if args.rank in [-1, 0]:
            self.writer = SummaryWriter(os.path.join("./train_log", 'train'))            

        model = HandNet(self.cfg)
        model.cuda(args.local_rank)

        decay = []
        no_decay = []
        bn_wd_skip = True
        for name, param in model.named_parameters():
            if ('bn' in name or 'bias' in name) and bn_wd_skip:
                no_decay.append(param)
            else:
                decay.append(param)

        per_param_args = [{'params': decay},
                        {'params': no_decay, 'weight_decay': 0.0}]

        self.optimizer = torch.optim.AdamW(per_param_args, lr=self.base_lr, weight_decay=self.weight_decay)
        self.grad_scaler = GradScaler()
        
        model = self.resume_train(model)

        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                            broadcast_buffers=True, find_unused_parameters=True)

        self.train_loader = build_train_loader(self.cfg["TRAIN"]["DATALOADER"]["MINIBATCH_SIZE_PER_DEVICE"])
        self.max_iter = self.cfg["TRAIN"]["DATALOADER"]["MINIBATCH_PER_EPOCH"]
        
        self.gpu_monitor = GPUMemoryMonitor()
        self.model = model
        self.model.train()

        if self.rank == 0:
            logger.info("Training start...")
            # logger.info("\n{}".format(model))


    def train_in_epoch(self):
        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.before_epoch()
            self.train_in_iter()
            self.after_epoch()

    def profile(self):
        self.before_train()
        self.before_epoch()
        self.epoch = 0

        log_path = "./train_log/log"
        wait = 2
        warmup = 3
        active = 10
        repeat = 2
        schedule = torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)
        tb_handler = torch.profiler.tensorboard_trace_handler(log_path)
        with torch.profiler.profile(
            schedule=schedule, on_trace_ready=tb_handler,
            record_shapes=True, profile_memory=True, with_stack=True
        ) as prof:
            for self.iter in range(self.max_iter):
                if self.iter >= (wait + warmup + active) * repeat:
                    break
                batch_data = next(self.train_loader)
                self.train_one_iter(batch_data)         
                prof.step() 


    def before_epoch(self):
        self.train_loader = build_train_loader(self.cfg["TRAIN"]["DATALOADER"]["MINIBATCH_SIZE_PER_DEVICE"])
        self.model.train()

    def after_epoch(self):
        self.save_ckpt()

    def train_in_iter(self):
        total_epoch_loss = 0.0
        valid_iter_count = 0
        
        for self.iter in range(self.max_iter):
            batch_data = next(self.train_loader)
            loss_val = self.train_one_iter(batch_data)
            if loss_val is not None:
                total_epoch_loss += loss_val
                valid_iter_count += 1

            if valid_iter_count > 0:
                self.current_epoch_loss = total_epoch_loss / valid_iter_count
            else:
                self.current_epoch_loss = float('inf')


    def stat_mem(self):
        mem_alloc = torch.cuda.memory_allocated(self.local_rank) / 1024**2
        mem_reserved = torch.cuda.memory_reserved(self.local_rank) / 1024**2
        mem_used = self.gpu_monitor.get_device_mem_info(self.local_rank).used / 1024**2
        mem_info = f"rank:{self.local_rank}, Mem: ({mem_alloc:.2f}/{mem_reserved:.2f}/{mem_used:.2f}) MB"
        print(mem_info)

    def train_one_iter(self, batch_data):
        iter_start_time = time.time()

        lr = get_learning_rate(self.epoch, self.iter, self.base_lr, self.max_iter, self.warmup_epoch, self.max_epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        image = Tensor(batch_data['img']).cuda(self.local_rank).float()
        del batch_data['img']

        for k in batch_data:
            batch_data[k] = Tensor(batch_data[k]).cuda(self.local_rank).float()

        tdata = time.time() - iter_start_time
        
        self.optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            losses = self.model(image, batch_data)
            loss = losses['total_loss']
        self.grad_scaler.scale(loss).backward()
        
        # 梯度监控: 检查nan或inf
        has_nan_inf = False
        if self.cfg['TRAIN'].get("CLIP_GRAD", None) is not None:
            self.grad_scaler.unscale_(self.optimizer)
            
            # # 检查梯度是否有nan或inf
            # for name, param in self.model.named_parameters():
            #     if param.grad is not None:
            #         if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
            #             has_nan_inf = True
            #             if self.rank == 0:
            #                 logger.warning(f"检测到异常梯度! 参数: {name}, nan: {torch.isnan(param.grad).any()}, inf: {torch.isinf(param.grad).any()}")
            #             break
            
            # if has_nan_inf:
            #     # 跳过这个batch,不更新参数
            #     if self.rank == 0:
            #         logger.warning(f"epoch {self.epoch}, iter {self.iter}: 跳过异常batch")
            #     self.optimizer.zero_grad()
            #     # 必须调用update()来重置GradScaler的状态，否则下次unscale_会报错
            #     self.grad_scaler.update()
            #     return
            
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg['TRAIN']['CLIP_GRAD']['MAX_NORM'])
        else:
            grad_norm = 0.0

        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        
        cur_time = time.time()
        if self.rank == 0 and self.iter % 10 == 0:
            ttrain = cur_time - iter_start_time
            mb_per_second = 1 / (cur_time - iter_start_time)
            result_str = f"rank {self.rank}/ {self.args.world_size}, e: {self.epoch}[{self.iter}/{self.max_iter}], {mb_per_second:.2f}mb/s," 
            result_str += f"lr: {lr :6f}, grad_norm: {grad_norm.item() :.6f}, "

            mem_alloc = torch.cuda.memory_allocated(self.local_rank) / 1024**2
            mem_reserved = torch.cuda.memory_reserved(self.local_rank) / 1024**2
            mem_used = self.gpu_monitor.get_device_mem_info(self.local_rank).used / 1024**2
            mem_info = f"Mem: ({mem_alloc:.2f}/{mem_reserved:.2f}/{mem_used:.2f}) MB"
            result_str += mem_info

            for k,v in losses.items():
                result_str +=f' {k} : {v.item():.5f}, '
            
            if tdata/ttrain > .05:
                result_str += f"dp/tot: {tdata/ttrain:.2g}"
            
            cur_step = self.iter + self.max_iter * self.epoch
            if self.rank == 0:
                self.writer.add_scalar("lr", lr, cur_step)
                for k, v in losses.items():
                    self.writer.add_scalar(f"losses/{k}", v.item(), cur_step)                

            logger.info(result_str)
        dist.barrier()

        return losses['total_loss'].item()


    def resume_train(self, model):
        self.start_epoch = 0
        if self.args.resume:
            logger.info("resume training")
            ckpt_file = os.path.join(self.log_model_dir, "epoch_200")

            if os.path.exists(ckpt_file):
                loc = 'cuda:{}'.format(self.local_rank)
                checkpoint = torch.load(open(ckpt_file, "rb"), map_location=loc)
                model.load_state_dict(checkpoint["state_dict"])
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self.grad_scaler.load_state_dict(checkpoint["scaler_state_dict"])
                start_epoch = checkpoint["epoch"]       

                self.best_loss = checkpoint.get("best_loss", float('inf'))
                
                self.start_epoch = start_epoch
                logger.info(
                    "loaded checkpoint '{}' (epoch {})".format(
                        self.args.resume, self.start_epoch
                    )
            )
        return model

    def validate(self):
        # 仅在主进程进行验证
        if self.rank != 0:
            return None

        logger.info(f"🚀 开始 Epoch {self.epoch} 的验证集评估...")
        
        val_cfg = self.cfg['VAL']
        bmk = val_cfg['BMK']
        
        # 构建验证集 DataLoader
        dataset = HandMeshEvalDataset(bmk["json_dir"], val_cfg["IMAGE_SHAPE"], bmk["scale_enlarge"], rot_angle=0)
        sampler = SequentialSampler(dataset)
        dataloader = DataLoader(dataset, sampler=sampler, batch_size=val_cfg["BATCH_SIZE"], num_workers=4, timeout=60)
        
        ROOT_INDEX = self.cfg['DATA'].get('ROOT_INDEX', 9)
        
        pred_uv_list, pred_joints_list, pred_vertices_list = [], [], []
        gt_joints_list, gt_vertices_list = [], []

        # 获取原始模型（去除 DDP 包装）
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.eval() # 切换到评估模式

        with torch.no_grad():
            for batch_data in tqdm(dataloader, desc=f"Val Epoch {self.epoch}"):
                for k in batch_data:
                    batch_data[k] = batch_data[k].cuda(self.local_rank).float()
                
                image = batch_data['img']
                K = batch_data['K']
                trans_matrix_2d = batch_data['trans_matrix_2d']
                trans_matrix_3d = batch_data['trans_matrix_3d']
                
                trans_matrix_2d_inv = torch.linalg.inv(trans_matrix_2d)        
                trans_matrix_3d_inv = torch.linalg.inv(trans_matrix_3d)
                
                # 模型推理
                res = model(image)
                joints = res["joints"].reshape(-1, 21, 3)
                uv = res["uv"].reshape(-1, 21, 2) * val_cfg['IMAGE_SHAPE'][0]
                vertices = res['vertices'].reshape(-1, 778, 3)
                
                # 对齐与坐标系转换
                joints_root = joints[:, ROOT_INDEX][:, None, :]
                joints = joints - joints_root
                vertices = vertices - joints_root
                        
                joints = (trans_matrix_3d_inv @ torch.transpose(joints, 1, 2)).transpose(1, 2) 
                vertices = (trans_matrix_3d_inv @ torch.transpose(vertices, 1, 2)).transpose(1, 2) 
                
                b, j = uv.shape[:2]
                pad = torch.ones((b, j, 1)).to(uv.device)
                uv = torch.concat([uv, pad], dim=2)        
                uv = (trans_matrix_2d_inv @ torch.transpose(uv, 1, 2)).transpose(1, 2)
                uv = uv[:, :, :2] / (uv[:, :, 2:] + 1e-7)

                pred_uv_list += uv.cpu().numpy().tolist()
                pred_joints_list += joints.cpu().numpy().tolist()
                pred_vertices_list += vertices.cpu().numpy().tolist()
                gt_joints_list += batch_data['xyz'].cpu().numpy().tolist()
                gt_vertices_list += batch_data['vertices'].cpu().numpy().tolist()

        # ==================== 指标计算 ====================
        eval_xyz, eval_xyz_aligned = EvalUtil(), EvalUtil()
        eval_mesh_err, eval_mesh_err_aligned = EvalUtil(num_kp=778), EvalUtil(num_kp=778)
        
        shape_is_mano = None
        
        for idx in range(len(gt_joints_list)):
            xyz = np.array(gt_joints_list[idx])
            verts = np.array(gt_vertices_list[idx])
            xyz_pred = np.array(pred_joints_list[idx])
            verts_pred = np.array(pred_vertices_list[idx])

            if not np.isfinite(xyz).all() or not np.isfinite(xyz_pred).all():
                continue

            # Not aligned errors
            eval_xyz.feed(xyz, np.ones_like(xyz[:, 0]), xyz_pred)

            if shape_is_mano is None:
                shape_is_mano = (verts_pred.shape[0] == verts.shape[0])

            if shape_is_mano:
                eval_mesh_err.feed(verts, np.ones_like(verts[:, 0]), verts_pred)

            # Align predictions
            xyz_pred_aligned = align_w_scale(xyz, xyz_pred)
            if shape_is_mano:
                verts_pred_aligned = align_w_scale(verts, verts_pred)
            
            # Aligned errors
            eval_xyz_aligned.feed(xyz, np.ones_like(xyz[:, 0]), xyz_pred_aligned)
            if shape_is_mano:
                eval_mesh_err_aligned.feed(verts, np.ones_like(verts[:, 0]), verts_pred_aligned)

        # 提取聚合指标
        xyz_mean3d, _, xyz_auc3d, _, _ = eval_xyz.get_measures(0.0, 0.05, 100)
        xyz_al_mean3d, _, xyz_al_auc3d, _, _ = eval_xyz_aligned.get_measures(0.0, 0.05, 100)
        
        log_str = f"Epoch {self.epoch} Val 结果:\n"
        log_str += f"[3D KP] AUC: {xyz_auc3d:.3f}, Mean: {xyz_mean3d * 100.0:.2f} cm\n"
        log_str += f"[3D KP ALIGNED] AUC: {xyz_al_auc3d:.3f}, Mean: {xyz_al_mean3d * 100.0:.2f} cm\n"
        
        if shape_is_mano:
            mesh_mean3d, _, mesh_auc3d, _, _ = eval_mesh_err.get_measures(0.0, 0.05, 100)
            mesh_al_mean3d, _, mesh_al_auc3d, _, _ = eval_mesh_err_aligned.get_measures(0.0, 0.05, 100)
            log_str += f"[MESH] AUC: {mesh_auc3d:.3f}, Mean: {mesh_mean3d * 100.0:.2f} cm\n"
            log_str += f"[MESH ALIGNED] AUC: {mesh_al_auc3d:.3f}, Mean: {mesh_al_mean3d * 100.0:.2f} cm"

        logger.info(log_str)

        # 写入 TensorBoard
        self.writer.add_scalar("Val/3D_KP_Mean_cm", xyz_al_mean3d * 100.0, self.epoch)
        self.writer.add_scalar("Val/Mesh_Mean_cm", mesh_al_mean3d * 100.0, self.epoch)

        # 恢复训练模式
        self.model.train()
        
        # 返回核心指标，用于判断是否保存最优模型（数值越小越好）
        return xyz_mean3d     
    def save_ckpt(self):
        #val_metric = self.validate()
        if self.rank == 0:
            logger.info("Dump model begin...")
            model = self.model
            model_to_save = model.module if hasattr(model, "module") else model

            current_loss = self.current_epoch_loss
            is_best = current_loss < self.best_loss
            if is_best:
                self.best_loss = current_loss
            
            checkpoint = {
                "epoch": self.epoch + 1,
                "state_dict": model_to_save.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.grad_scaler.state_dict(),
                "best_loss": self.best_loss,
            }

            if not os.path.exists(self.log_model_dir):
                os.mkdir(self.log_model_dir)

            latest_ckp_path = os.path.join(
                self.log_model_dir, "latest")
            with open(latest_ckp_path, 'wb') as fobj:
                torch.save(checkpoint, fobj)

            if is_best:
                best_ckp_path =os.path.join(
                    self.log_model_dir, "best"
                )
                with open(best_ckp_path, 'wb') as fobj:
                    torch.save(checkpoint, fobj)
            
            if (self.epoch + 1) % self.dump_epoch_interval == 0:
                ckp_path = os.path.join(self.log_model_dir, f"epoch_{self.epoch + 1}")
                with open(ckp_path, 'wb') as fobj:
                    torch.save(checkpoint, fobj)
         
            logger.info("Dump model Done !")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")

    parser.add_argument('--dist_backend', default='nccl',
                        type=str, help='distributed backend')
    parser.add_argument('--seed', default=0, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--distributed', default=False, type=bool)
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if args.world_size > 1:
            torch.cuda.manual_seed_all(args.seed)
            
            
    trainer = Trainer(_CONFIG, args)
    trainer.train()
    # trainer.profile()



if __name__ == "__main__":
    main()
