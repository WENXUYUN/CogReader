import os
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from Dataset.HCPDataset import create_dataloader
from Model.utils.config import Config
from tqdm import tqdm
import time
from torch.optim.lr_scheduler import StepLR
from Model.STEncoder import STEncoder
from Model.STDecoder import STDecoder



MASK_RATIO = 0.75
MASK_WEIGHT = 0.7
EPOCH_NUM = 10
LR = 1e-4

os.environ["CUDA_VISIBLE_DEVICES"] = "3"
dist.init_process_group("nccl")
local_rank = int(os.environ["LOCAL_RANK"])
rank = int(os.environ["RANK"])
torch.cuda.set_device(local_rank)
world_size = dist.get_world_size()  # 获取进程总数



def zscore_and_remove_nan(batch_data):
    batch_data_cpu = batch_data.cpu().numpy()

    batch_data_cpu = np.nan_to_num(batch_data_cpu, nan=0.0, posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min)

    mean = np.nanmean(batch_data_cpu, axis=1, keepdims=True)
    std = np.nanstd(batch_data_cpu, axis=1, keepdims=True)

    zscore_data = (batch_data_cpu - mean) / (std + 1e-6)

    zscore_data = np.nan_to_num(zscore_data, nan=0.0)

    return torch.tensor(zscore_data, dtype=torch.float32).to(batch_data.device)



def compute_weighted_mse_loss(x, reconstructed_x, mask, mask_weight=5.0):
    masked_loss = ((x - reconstructed_x) ** 2) * mask
    masked_loss = masked_loss.sum() / mask.sum().clamp(min=1)

    non_mask = 1 - mask
    non_masked_loss = ((x - reconstructed_x) ** 2) * non_mask
    non_masked_loss = non_masked_loss.sum() / non_mask.sum().clamp(min=1)


    total_loss = mask_weight * masked_loss + non_masked_loss
    return total_loss



def train_one_epoch(train_loader, encoder, encoder_optimizer, decoder, decoder_optimizer):
    encoder.train()
    decoder.train()
    epoch_loss = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)

    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    for count,(surface_data) in enumerate(pbar):
        batch = surface_data.to(local_rank, dtype=torch.float32)
        x_l = batch[:, :, :642]
        x_r = batch[:, :, 2562:3204]
        batch = torch.cat((x_l, x_r), dim=-1)
        batch =zscore_and_remove_nan(batch_data=batch)

        fMRI_embed, mask = encoder.module.forward_phase1(batch, mask_ratio=MASK_RATIO)
        reconstructed = decoder.module.reconstruct_phase1(fMRI_embed)
        loss = compute_weighted_mse_loss(batch, reconstructed, mask,mask_weight=MASK_WEIGHT)
        loss.backward()
        encoder_optimizer.step()
        encoder_optimizer.zero_grad()
        decoder_optimizer.step()
        decoder_optimizer.zero_grad()

        epoch_loss += loss.item()

    epoch_loss = epoch_loss / len(train_loader)

    return epoch_loss

def validate_one_epoch(valid_loader, encoder,decoder):
    encoder.eval()
    decoder.eval()
    epoch_loss = 0
    with torch.no_grad():

        pbar = tqdm(valid_loader, desc="Validation", leave=False)


        for batch_idx,(surface_data) in enumerate(pbar):
            batch = surface_data.to(local_rank, dtype=torch.float32)
            x_l = batch[:, :, :642]
            x_r = batch[:, :, 2562:3204]
            batch = torch.cat((x_l, x_r), dim=-1)
            batch = zscore_and_remove_nan(batch_data=batch)

            fMRI_embed, mask = encoder.module.forward_phase1(batch, mask_ratio=MASK_RATIO)
            reconstructed = decoder.module.reconstruct_phase1(fMRI_embed)

            loss = compute_weighted_mse_loss(batch, reconstructed, mask, mask_weight=MASK_WEIGHT)
            epoch_loss += loss.item()

    epoch_loss = epoch_loss / len(valid_loader)

    return epoch_loss


def train(train_loader, val_loader, encoder, encoder_optimizer, encoder_scheduler,
            decoder, decoder_optimizer, decoder_scheduler,
          num_epochs,train_sampler,val_sampler,save_path=""):
    loss_list = []
    test_loss_list = []
    best_loss = float('inf')
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)

        print(f"Epoch {epoch + 1}/{num_epochs}")
        start_time = time.time()

        epoch_loss = train_one_epoch(train_loader, encoder, encoder_optimizer, decoder, decoder_optimizer)

        loss_list.append(epoch_loss.item())

        epoch_duration = time.time() - start_time

        print(f"Train MSE Loss: {epoch_loss:.4f}, Time: {epoch_duration:.2f} seconds")

        if encoder_scheduler:
            encoder_scheduler.step()  # 更新学习率
        if decoder_scheduler:
            decoder_scheduler.step()  # 更新学习率


        start_time = time.time()
        val_loss = validate_one_epoch(val_loader, encoder,decoder)
        test_loss_list.append(val_loss.item())

        epoch_duration = time.time() - start_time

        print(f"Test MSE Loss: {val_loss:.4f}, Time: {epoch_duration:.2f} seconds")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(encoder.state_dict(), save_path + 'Model/Phase1_encoder.pth')
            torch.save(decoder.state_dict(), save_path + 'Model/Phase1_decoder.pth')

            print(f"Model saved with validation loss: {val_loss:.4f}")



def load_model(model, save_path):
    checkpoint = torch.load(save_path, weights_only=False)
    model.load_state_dict(checkpoint)
    return model


def Phase1():
    length_list = [20]
    for len_idx in length_list:
        data_dir = ""
        save_path = ""
        Model_path = save_path + "Model"
        os.makedirs(save_path, exist_ok=True)
        os.makedirs(Model_path, exist_ok=True)
        num_epochs = EPOCH_NUM
        learning_rate = LR

        cfg = Config()
        encoder = STEncoder(cfg,len_idx)
        encoder = encoder.to(local_rank)
        encoder = DDP(encoder, device_ids=[local_rank])

        decoder = STDecoder(cfg,len_idx)
        decoder = decoder.to(local_rank)
        decoder = DDP(decoder, device_ids=[local_rank])

        encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=learning_rate)
        decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=learning_rate)


        print("loading data....")
        train_data, val_data = create_dataloader(
            data_dir=data_dir,
            random_state=39,
            test_size=0.2,
            length=len_idx
        )

        train_sampler = DistributedSampler(train_data)
        val_sampler = DistributedSampler(val_data)
        train_loader = DataLoader(train_data, batch_size=2, sampler=train_sampler, num_workers=4)
        val_loader = DataLoader(val_data, batch_size=2, sampler=val_sampler, num_workers=4)


        print("loading data success!!!")
        print(f"train dataset: {len(train_loader)}")
        print(f"test dataset: {len(val_loader)}")
        print(f"Processing length: {len_idx}")

        encoder_scheduler = StepLR(encoder_optimizer, step_size=5, gamma=0.5)
        decoder_scheduler = StepLR(decoder_optimizer, step_size=5, gamma=0.5)

        train(train_loader, val_loader, encoder, encoder_optimizer, encoder_scheduler,
              decoder, decoder_optimizer, decoder_scheduler,
              num_epochs,train_sampler,val_sampler,save_path)


if __name__ == '__main__':
    Phase1()
