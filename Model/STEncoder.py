import torch
import torch.nn as nn
from Model.utils.util import positionalencoding1d
import random
from Model.utils.config import Config
from Model.utils.Layers import SpatialTransformer, TemporalTransformer, Decoder



class STEncoder(nn.Module):
    def __init__(self, cfg: Config, Length):
        super(STEncoder, self).__init__()
        self.num_nodes = cfg.node_sz
        self.num_time_points = Length

        self.feature_dim = 1


        self.spatial_linear = nn.Linear(self.feature_dim, cfg.sf_embed_dim)
        self.sf_pos_embed = nn.Parameter(torch.zeros(1, self.num_nodes, cfg.sf_embed_dim), requires_grad=True)
        self.sfl = SpatialTransformer(cfg.sf_embed_dim, cfg.sf_num_heads, cfg.sf_num_layers)
        
        self.tf_pos_embed = nn.Parameter(torch.zeros(1, self.num_time_points, cfg.tf_embed_dim), requires_grad=True)

        self.temporal_linear = nn.Linear(self.num_nodes * cfg.sf_embed_dim, cfg.tf_embed_dim)
        self.tfl = TemporalTransformer(cfg.tf_embed_dim, cfg.tf_num_heads, cfg.tf_num_layers)


        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, cfg.sf_embed_dim), requires_grad=True)

        self.initialize_weights()



    def initialize_weights(self):
        sf_pos_embed = positionalencoding1d(self.sf_pos_embed.shape[-1], self.sf_pos_embed.shape[-2])
        self.sf_pos_embed.data.copy_(sf_pos_embed.float().unsqueeze(0))

        tf_pos_embed = positionalencoding1d(self.tf_pos_embed.shape[-1], self.tf_pos_embed.shape[-2])
        self.tf_pos_embed.data.copy_(tf_pos_embed.float().unsqueeze(0))

        torch.nn.init.normal_(self.mask_token, std=.02)


    def random_masking(self, mask_ratio, x):
        batch, num_time_points, num_nodes, feature_dim = x.shape

        total_elements = num_time_points * num_nodes
        num_masked_elements = int(total_elements * mask_ratio)

        mask = torch.zeros(batch, num_time_points, num_nodes, device=x.device)

        for i in range(batch):
            masked_indices = random.sample(range(total_elements), num_masked_elements)
            for idx in masked_indices:
                t = idx // num_nodes
                n = idx % num_nodes
                mask[i, t, n] = 1

        masked_x = x.clone()
        masked_x[mask.bool()] = self.mask_token

        return masked_x, mask


    def wise_random_masking(self, x, attn, mask_ratio, ratio_highest_attention):
        batch, num_time_points, num_nodes,_ = x.shape

        num_masked_time_points = int(num_time_points * mask_ratio)
        num_high_attention = int(num_masked_time_points * ratio_highest_attention)
        num_low_attention = num_masked_time_points - num_high_attention
        mask = torch.zeros(batch, num_time_points, num_nodes, device=x.device)

        attn_weights = torch.sum(attn, dim=1) - torch.diagonal(attn, offset=0, dim1=1, dim2=2)

        for i in range(batch):
            all_indices = list(range(num_time_points))
            random_masked_indices = random.sample(all_indices, num_masked_time_points)
            selected_attn_weights = attn_weights[i][random_masked_indices]
            sorted_indices = torch.argsort(selected_attn_weights, descending=True)
            high_attention_indices = [random_masked_indices[idx] for idx in sorted_indices[:num_high_attention]]
            low_attention_indices = [random_masked_indices[idx] for idx in sorted_indices[num_high_attention:]]

            for t in high_attention_indices:
                mask_nodes = random.sample(range(num_nodes), k=int(0.75 * num_nodes))
                mask[i, t, mask_nodes] = 1

            for t in low_attention_indices:
                mask_nodes = random.sample(range(num_nodes), k=int(0.4 * num_nodes))
                mask[i, t, mask_nodes] = 1


        masked_x = x.clone()
        masked_x[mask.bool()] = self.mask_token

        return masked_x, mask



    def forward_phase1(self, x, mask_ratio=0.5):
        batch_size, num_time_points, num_nodes = x.shape

        x = x.unsqueeze(-1)
        sfx = self.spatial_linear(x)
        masked_x, mask = self.random_masking(mask_ratio, sfx)

        reshaped_x = masked_x.reshape(batch_size * num_time_points, num_nodes, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)

        final_sf = sf.view(batch_size, num_time_points, -1)

        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        return final_tf, mask


    def forward_phase2(self, x, tr_weights, mask_ratio=0.5,ratio_highest_attention=0.5):
        batch_size, num_time_points, num_nodes = x.shape

        x = x.unsqueeze(-1)
        sfx = self.spatial_linear(x)
        masked_x, mask = self.wise_random_masking(sfx, tr_weights, mask_ratio, ratio_highest_attention)

        reshaped_x = masked_x.reshape(batch_size * num_time_points, num_nodes, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)

        final_sf = sf.view(batch_size, num_time_points, -1)
        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        final_tf = self.tfl(tf)

        return final_tf, mask


    def forward_generation(self, x):
        batch_size, num_time_points, num_nodes = x.shape

        x = x.unsqueeze(-1)
        sfx = self.spatial_linear(x)

        reshaped_x = sfx.reshape(batch_size * num_time_points, num_nodes, -1)
        reshaped_x = reshaped_x + self.sf_pos_embed
        sf, sum_attn = self.sfl(reshaped_x)

        final_sf = sf.view(batch_size, num_time_points, -1)
        tf = self.temporal_linear(final_sf)
        tf = tf + self.tf_pos_embed[:, :num_time_points, :]
        embedding = self.tfl(tf)
        return embedding