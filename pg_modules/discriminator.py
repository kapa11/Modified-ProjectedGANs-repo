from functools import partial
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from pg_modules.blocks import DownBlock, DownBlockPatch, conv2d
from pg_modules.projector import F_RandomProj
from pg_modules.diffaug import DiffAugment



class SingleDisc(nn.Module):
    def __init__(self, nc=None, ndf=None, start_sz=256, end_sz=8, head=None, separable=False, patch=False):
        super().__init__()
        channel_dict = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64, 128: 64,
                        256: 32, 512: 16, 1024: 8}

        # interpolate for start sz that are not powers of two
        if start_sz not in channel_dict.keys():
            sizes = np.array(list(channel_dict.keys()))
            start_sz = sizes[np.argmin(abs(sizes - start_sz))]
        self.start_sz = start_sz

        # if given ndf, allocate all layers with the same ndf
        if ndf is None:
            nfc = channel_dict
        else:
            nfc = {k: ndf for k, v in channel_dict.items()}

        # for feature map discriminators with nfc not in channel_dict
        # this is the case for the pretrained backbone (midas.pretrained)
        if nc is not None and head is None:
            nfc[start_sz] = nc

        layers = []

        # Head if the initial input is the full modality
        if head:
            layers += [conv2d(nc, nfc[256], 3, 1, 1, bias=False),
                       nn.LeakyReLU(0.2, inplace=True)]

        # Down Blocks - use adaptive strategy for small feature maps
        DB = partial(DownBlockPatch, separable=separable) if patch else partial(DownBlock, separable=separable)
        
        # Only downsample if we won't go below 4x4
        current_sz = start_sz
        while current_sz > end_sz and current_sz > 4:
            layers.append(DB(nfc[current_sz], nfc[current_sz//2]))
            current_sz = current_sz // 2
        
        # If we're at a small resolution, use 3x3 convs instead of downsampling
        if current_sz > end_sz:
            while current_sz > end_sz:
                # Use 3x3 conv without downsampling for very small feature maps
                layers.append(nn.Sequential(
                    conv2d(nfc[current_sz], nfc[current_sz//2], 3, 1, 1, bias=False),
                    nn.LeakyReLU(0.2, inplace=True)
                ))
                current_sz = current_sz // 2

        # Final output layer with adaptive kernel size
        if end_sz <= 4:
            # Use 3x3 or 1x1 kernel for small feature maps
            final_kernel = 3 if end_sz == 4 else 1
            final_padding = 1 if end_sz == 4 else 0
        else:
            final_kernel = 4
            final_padding = 1
            
        layers.append(conv2d(nfc[end_sz], 1, final_kernel, 1, final_padding, bias=False))
        self.main = nn.Sequential(*layers)

    def forward(self, x, c):
        return self.main(x)



class SingleDiscCond(nn.Module):
    def __init__(self, nc=None, ndf=None, start_sz=256, end_sz=8, head=None, separable=False, patch=False, c_dim=1000, cmap_dim=64, embedding_dim=128):
        super().__init__()
        self.cmap_dim = cmap_dim

        # midas channels
        channel_dict = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64, 128: 64,
                        256: 32, 512: 16, 1024: 8}

        # interpolate for start sz that are not powers of two
        if start_sz not in channel_dict.keys():
            sizes = np.array(list(channel_dict.keys()))
            start_sz = sizes[np.argmin(abs(sizes - start_sz))]
        self.start_sz = start_sz

        # if given ndf, allocate all layers with the same ndf
        if ndf is None:
            nfc = channel_dict
        else:
            nfc = {k: ndf for k, v in channel_dict.items()}

        # for feature map discriminators with nfc not in channel_dict
        # this is the case for the pretrained backbone (midas.pretrained)
        if nc is not None and head is None:
            nfc[start_sz] = nc

        layers = []

        # Head if the initial input is the full modality
        if head:
            layers += [conv2d(nc, nfc[256], 3, 1, 1, bias=False),
                       nn.LeakyReLU(0.2, inplace=True)]

        # Down Blocks - use adaptive strategy for small feature maps
        DB = partial(DownBlockPatch, separable=separable) if patch else partial(DownBlock, separable=separable)
        
        # Only downsample if we won't go below 4x4
        current_sz = start_sz
        while current_sz > end_sz and current_sz > 4:
            layers.append(DB(nfc[current_sz], nfc[current_sz//2]))
            current_sz = current_sz // 2
        
        # If we're at a small resolution, use 3x3 convs instead of downsampling
        if current_sz > end_sz:
            while current_sz > end_sz:
                layers.append(nn.Sequential(
                    conv2d(nfc[current_sz], nfc[current_sz//2], 3, 1, 1, bias=False),
                    nn.LeakyReLU(0.2, inplace=True)
                ))
                current_sz = current_sz // 2
                
        self.main = nn.Sequential(*layers)

        # additions for conditioning on class information
        # Use adaptive kernel size
        cls_kernel = 3 if end_sz <= 4 else 4
        cls_padding = 1 if end_sz <= 4 else 1
        self.cls = conv2d(nfc[end_sz], self.cmap_dim, cls_kernel, 1, cls_padding, bias=False)
        
        self.embed = nn.Embedding(num_embeddings=c_dim, embedding_dim=embedding_dim)
        self.embed_proj = nn.Sequential(
            nn.Linear(self.embed.embedding_dim, self.cmap_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x, c):
        h = self.main(x)
        out = self.cls(h)

        # conditioning via projection
        cmap = self.embed_proj(self.embed(c.argmax(1))).unsqueeze(-1).unsqueeze(-1)
        out = (out * cmap).sum(dim=1, keepdim=True) * (1 / np.sqrt(self.cmap_dim))

        return out



class MultiScaleD(nn.Module):
    def __init__(
        self,
        channels,
        resolutions,
        num_discs=None,
        proj_type=2,  # 0 = no projection, 1 = cross channel mixing, 2 = cross scale mixing
        cond=0,
        separable=False,
        patch=False,
        **kwargs,
    ):
        super().__init__()

        # Automatically determine num_discs based on available resolutions
        if num_discs is None:
            num_discs = len(resolutions)
        
        # Clamp to available resolutions
        num_discs = min(num_discs, len(resolutions))
        assert num_discs >= 1

        # the first disc is on the lowest level of the backbone
        self.disc_in_channels = channels[:num_discs]
        self.disc_in_res = resolutions[:num_discs]
        Disc = SingleDiscCond if cond else SingleDisc

        mini_discs = []
        for i, (cin, res) in enumerate(zip(self.disc_in_channels, self.disc_in_res)):
            start_sz = res if not patch else 16
            # Use smaller end_sz for very small input resolutions
            end_sz = max(4, min(8, start_sz // 2))
            mini_discs += [str(i), Disc(nc=cin, start_sz=start_sz, end_sz=end_sz, separable=separable, patch=patch)],
        self.mini_discs = nn.ModuleDict(mini_discs)

    def forward(self, features, c):
        all_logits = []
        for k, disc in self.mini_discs.items():
            all_logits.append(disc(features[k], c).view(features[k].size(0), -1))

        all_logits = torch.cat(all_logits, dim=1)
        return all_logits



class ProjectedDiscriminator(torch.nn.Module):
    def __init__(
        self,
        diffaug=True,
        interp224=True,
        backbone_kwargs={},
        **kwargs
    ):
        super().__init__()
        self.diffaug = diffaug
        self.interp224 = interp224
        self.feature_network = F_RandomProj(**backbone_kwargs)
        self.discriminator = MultiScaleD(
            channels=self.feature_network.CHANNELS,
            resolutions=self.feature_network.RESOLUTIONS,
            **backbone_kwargs,
        )

    def train(self, mode=True):
        self.feature_network = self.feature_network.train(False)
        self.discriminator = self.discriminator.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def forward(self, x, c):
        if self.diffaug:
            x = DiffAugment(x, policy='color,translation,cutout')

        if self.interp224:
            x = F.interpolate(x, 224, mode='bilinear', align_corners=False)

        features = self.feature_network(x)
        logits = self.discriminator(features, c)

        return logits
