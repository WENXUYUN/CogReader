import torch
import torch.nn as nn
from Model.utils.util import positionalencoding1d
import random
from Model.utils.config import Config
from Model.utils.Layers import SpatialTransformer, TemporalTransformer, Decoder



class STDecoder(nn.Module):
    def __init__(self, cfg: Config,Length):
        super(STDecoder, self).__init__()
        self.num_nodes = cfg.node_sz
        self.num_time_points = Length

        # Feature dimension
        self.feature_dim = 1

        # Decoder
        self.linear3 = nn.Linear(cfg.tf_embed_dim, cfg.decoder_embed_dim)
        self.decoder = Decoder(cfg.decoder_embed_dim, cfg.decoder_num_heads, cfg.decoder_num_layers)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, cfg.max_num_pos, cfg.decoder_embed_dim), requires_grad=False)
        #self.head = nn.Linear(cfg.decoder_embed_dim, self.feature_dim)
        self.head = nn.Linear(cfg.decoder_embed_dim, self.num_nodes * cfg.sf_embed_dim)
        self.decoder_linear = nn.Linear(cfg.sf_embed_dim, self.feature_dim)

        self.initialize_weights()


    def initialize_weights(self):
        decoder_pos_embed = positionalencoding1d(self.decoder_pos_embed.shape[-1], self.decoder_pos_embed.shape[-2])
        self.decoder_pos_embed.data.copy_(decoder_pos_embed.float().unsqueeze(0))



    def reconstruct_phase1(self, x):
        batch_size, num_time_points, _ = x.shape

        df = self.linear3(x)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)
        recon_x = recon_x.view(batch_size, num_time_points, self.num_nodes, -1)
        reconx = self.decoder_linear(recon_x).squeeze(-1)
        return reconx




    def forward_phase2(self, x, tr_weights, mask_ratio=0.5,ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape

        masked_x, mask = self.wise_random_masking(x, tr_weights, mask_ratio, ratio_highest_attention)
        masked = masked_x

        masked_x = self.linear1(masked_x)
        reshaped_x = masked_x.reshape(batch_size * num_time_points, num_nodes, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)

        final_sf = sf.view(batch_size, num_time_points, -1)
        tf = self.linear2(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        df = self.linear3(final_tf)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)
        recon_x = recon_x.view(batch_size, num_time_points, num_nodes, 1)
        recon_x = recon_x.squeeze(-1)

        return recon_x, mask, masked



    def forward_raw_phase2(self, x, tr_weights, mask_ratio=0.5,ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape
        target = x

        x = x.unsqueeze(-1)

        # masked_x, mask = self.mask_with_weights(x, tr_weights, mask_ratio)
        masked_x, mask,_,_ = self.wise_random_masking(x, tr_weights, mask_ratio, ratio_highest_attention)

        masked_x = self.linear1(masked_x)
        # masked_x = self.linear1(x)
        reshaped_x = masked_x.reshape(batch_size * num_time_points, num_nodes, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)
        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.linear2(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        df = self.linear3(final_tf)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)
        recon_x = recon_x.view(batch_size, num_time_points, num_nodes, 1)
        recon_x = recon_x.squeeze(-1)

        prediction = recon_x

        perceptual_loss = self.perceptual_loss(prediction, target)

        return recon_x, mask, perceptual_loss



    def forward_patch_phase2(self, x, tr_weights, mask_ratio=0.5,ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape
        target = x

        patched_x, pad_len = self.patchify(x)  # (batch_size, num_time_points, num_patches, patch_size)
        masked_x, mask,_,_ = self.wise_random_masking(patched_x, tr_weights, mask_ratio, ratio_highest_attention,x)

        masked_x = self.patch_embed(masked_x)  # (batch_size, num_time_points, num_patches, sf_embed_dim)

        reshaped_x = masked_x.reshape(batch_size * num_time_points, self.num_patches, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)
        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        df = self.linear3(final_tf)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)
        recon_x = recon_x.view(batch_size, num_time_points, self.num_patches, self.patch_size)
        recon_x = self.unpatchify(recon_x,pad_len)


        prediction = recon_x
        perceptual_loss = self.perceptual_loss(prediction, target)


        return recon_x, mask,perceptual_loss


    def forward_wo_text_phase2(self, x, tr_weights, mask_ratio=0.5,ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape
        target = x

        patched_x, pad_len = self.patchify(x)  # (batch_size, num_time_points, num_patches, patch_size)
        masked_x, mask,_,_ = self.random_masking(patched_x, mask_ratio ,x)

        masked_x = self.patch_embed(masked_x)  # (batch_size, num_time_points, num_patches, sf_embed_dim)

        reshaped_x = masked_x.reshape(batch_size * num_time_points, self.num_patches, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)
        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        df = self.linear3(final_tf)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)
        recon_x = recon_x.view(batch_size, num_time_points, self.num_patches, self.patch_size)
        recon_x = self.unpatchify(recon_x,pad_len)


        prediction = recon_x
        perceptual_loss = self.perceptual_loss(prediction, target)


        return recon_x, mask,perceptual_loss


    def forward_draw_phase2(self, x, tr_weights, mask_ratio=0.5, ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape

        # 时间点特征初始化
        patched_x, pad_len = self.patchify(x)  # (batch_size, num_time_points, num_patches, patch_size)

        masked_x, mask,raw_masked_x, x_mask = self.wise_random_masking(patched_x, tr_weights, mask_ratio, ratio_highest_attention,x)


        # Flatten patches and project
        masked_x = self.patch_embed(masked_x)  # (batch_size, num_time_points, num_patches, sf_embed_dim)

        # Spatial feature learning
        reshaped_x = masked_x.reshape(batch_size * num_time_points, self.num_patches, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)
        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        df = self.linear3(final_tf)
        df = df + self.decoder_pos_embed[:, :num_time_points, :]
        final_df = self.decoder(df)

        recon_x = self.head(final_df)

        recon_x = recon_x.view(batch_size, num_time_points, self.num_patches, self.patch_size)

        # Unpatchify
        recon_x = self.unpatchify(recon_x, pad_len)


        return recon_x, x_mask, raw_masked_x


    def forward_generation(self, x):
        batch_size, num_time_points, num_nodes = x.shape

        patched_x, pad_len = self.patchify(x)  # (batch_size, num_time_points, num_patches, patch_size)
        patched_x = self.patch_embed(patched_x)  # (batch_size, num_time_points, num_patches, sf_embed_dim)
        reshaped_x = patched_x.reshape(batch_size * num_time_points, self.num_patches, -1)

        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)
        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        embedding = self.tfl(tf)
        return embedding