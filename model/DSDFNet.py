import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('../')
# --------------------
# 导入模型模块
# --------------------
from utils.pooling import *
from einops import rearrange
import numbers
import copy
from pytorch_wavelets import DWTForward

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)
class ResNet(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride), nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out
class Down_wt(nn.Module):
    def __init__(self, in_ch):
        super(Down_wt, self).__init__()
        self.wt = DWTForward(J=1, mode='zero', wave='haar')
        self.conv_bn_relu = nn.Conv2d(in_ch, in_ch*2, kernel_size=1, stride=1)
    def forward(self, x):
        size = x.shape[2:]
        yL, yH = self.wt(x)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        x =y_HL+ y_LH + y_HH
        x = F.interpolate(x, size=size, mode='nearest')
        x = self.conv_bn_relu(x)
        return x
class WDE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv3x3 = nn.Conv2d(dim, dim, kernel_size=3, padding=3 // 2, groups=dim)
        self.dwconv3x3_2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv_0 = DynamicSpatialAttention(in_channels=dim)
        self.act = nn.GELU()
        self.conv_1 = nn.Conv2d(dim, dim, 1, 1, 0)
    def forward(self, x):
        v = self.dwconv3x3(x)
        attn = self.dwconv3x3_2(x)
        attn = self.conv_0(attn)
        attn = self.act(attn)
        attn = self.conv_1(attn)
        attn = torch.tanh(attn)
        res = attn.mul(v)
        return res
class simam_imt(torch.nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(simam_imt, self).__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda
    def __repr__(self):
        s = self.__class__.__name__ + '('
        s += ('lambda=%f)' % self.e_lambda)
        return s
    @staticmethod
    def get_module_name():
        return "simam"
    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return y
class CAA(nn.Module):
    def __init__(self, dim=36, scale=8):
        super(CAA, self).__init__()
        self.down_scale = scale
        self.conv1_0 = nn.Conv2d(dim, dim * 2, 1, 1, 0)
        self.conv1_1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.conv1_2 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.alpha = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.belt = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.gelu = nn.GELU()
        self.WDE = WDE(dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.simam_imt = simam_imt()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid())
    def forward(self, f):
        _, _, h, w = f.shape
        y, x = self.conv1_0(f).chunk(2, dim=1) 
        # 分支2 
        e_t = self.simam_imt(x)
        e_l = self.dwconv(F.adaptive_avg_pool2d(x, (h // self.down_scale, w // self.down_scale)))
        x_caa = F.interpolate(self.gelu(self.conv1_1(e_l * self.alpha)), size=(h, w), mode='nearest') +  e_t * self.belt
        x_l = x * x_caa
        # 分支1 
        y_d = self.WDE(y)
        # 分支1、2相加 
        out = x_l + y_d
        # 分支3注意力
        out = self.ca(out) * out
        out = self.conv1_2(out)
        return out
class PSAA(nn.Module):
    def __init__(self, in_dim, out_dim, scale):
        super(PSAA, self).__init__()
        self.LG_att = CAA(in_dim, scale)
        self.Conv3 = nn.Sequential(
            nn.Conv2d(in_channels=in_dim, out_channels=out_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True))
        self.Conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True))
    def forward(self, x):
        x_f = x + self.LG_att(x)
        out = self.Conv3(x_f) + self.Conv1(x_f)
        return out
class DynamicSpatialAttention(nn.Module):
    def __init__(self, in_channels=32, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size

        # 分支 1: 平均池化 -> 生成平均卷积核
        self.kernel_generator_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, kernel_size**2, kernel_size=1)
        )
        # 分支 2: 最大池化 -> 生成最大卷积核
        self.kernel_generator_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, kernel_size**2, kernel_size=1)
        )

        self.interaction = nn.Sequential(
            nn.Conv2d(2 * kernel_size**2, kernel_size**2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(kernel_size**2, kernel_size**2, kernel_size=1)
        )
        self.fusion_conv = nn.Conv2d(2, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape

        kernels_avg = self.kernel_generator_avg(x).view(B, 1, self.kernel_size, self.kernel_size)
        kernels_max = self.kernel_generator_max(x).view(B, 1, self.kernel_size, self.kernel_size)
        k_avg_raw = self.kernel_generator_avg(x)  # [B, k*k, 1, 1]
        k_max_raw = self.kernel_generator_max(x)  # [B, k*k, 1, 1]
        kernels_concat = torch.cat([k_avg_raw, k_max_raw], dim=1) # [B, 2*k*k, 1, 1]
        kernels_fused = self.interaction(kernels_concat).view(B, 1, self.kernel_size, self.kernel_size)

        x_mean = x.mean(dim=1, keepdim=True)
        x_mean_g = x_mean.view(1, B, H, W)
        x_max = x.max(dim=1, keepdim=True)[0]
        x_max_g = x_max.view(1, B, H, W)
        x_concat = torch.cat([x_mean, x_max], dim=1) # (B, 2, H, W)
        x_fused = self.fusion_conv(x_concat)
        x_fused_g = x_fused.view(1, B, H, W)

        att_avg = F.conv2d(x_max_g, weight=kernels_avg, padding=self.kernel_size // 2, groups=B)
        att_avg = att_avg.view(B, 1, H, W)
        att_avg = self.sigmoid(att_avg)
        out_avg = x * att_avg

        att_max = F.conv2d(x_mean_g, weight=kernels_max, padding=self.kernel_size // 2, groups=B)
        att_max = att_max.view(B, 1, H, W)
        att_max = self.sigmoid(att_max)
        out_max = x * att_max

        att_fused = F.conv2d(x_fused_g, weight=kernels_fused, padding=self.kernel_size // 2, groups=B)
        att_fused = att_fused.view(B, 1, H, W)
        att_fused = self.sigmoid(att_fused)
        out_fused = x * att_fused

        return out_avg + out_max + out_fused
class CPCA_ChannelAttention(nn.Module):
    def __init__(self, input_channels, internal_neurons):
        super(CPCA_ChannelAttention, self).__init__()
        self.fc1 = nn.Conv2d(in_channels=input_channels, out_channels=internal_neurons, kernel_size=1, stride=1, bias=True)
        self.fc2 = nn.Conv2d(in_channels=internal_neurons, out_channels=input_channels, kernel_size=1, stride=1, bias=True)
        self.input_channels = input_channels
    def forward(self, inputs):
        x1 = F.adaptive_avg_pool2d(inputs, output_size=(1, 1))
        x1 = self.fc1(x1)
        x1 = F.relu(x1, inplace=True)
        x1 = self.fc2(x1)
        x1 = torch.sigmoid(x1)
        x2 = F.adaptive_max_pool2d(inputs, output_size=(1, 1))
        x2 = self.fc1(x2)
        x2 = F.relu(x2, inplace=True)
        x2 = self.fc2(x2)
        x2 = torch.sigmoid(x2)
        x = x1 + x2
        x = x.view(-1, self.input_channels, 1, 1)
        return inputs * x
class CDFIM(nn.Module):
    def __init__(self, channels, out_channels, channelAttention_reduce=4):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=(1, 1), padding=0)
        self.ca = CPCA_ChannelAttention(input_channels=channels, internal_neurons=channels // channelAttention_reduce)
        self.dsa = DynamicSpatialAttention(in_channels=channels, kernel_size=3)
        self.conv2 = nn.Conv2d(channels, out_channels, kernel_size=(1, 1), padding=0)
        self.act = nn.GELU()
    def forward(self, x):
        inputs = x[0] - x[1]
        inputs = self.conv1(inputs)
        inputs = self.act(inputs)
        inputs = self.ca(inputs)
        inputs0 = inputs + x[0]
        inputs1 = inputs + x[1]
        inputs = inputs0 + inputs1
        out = self.dsa(inputs)
        out = self.conv2(out)
        return out
""""修改点4:模型名称"""
class DSDFNet(nn.Module):
    def __init__(self, size, input_channels, block=ResNet, psaa_scale=8):  
        super().__init__()
        param_channels = [16, 32, 64, 128]  
        param_blocks = [2, 2, 2, 2]
        self.psaa_scale = psaa_scale 
        # --------------------
        # 下采样、上采样
        # --------------------
        self.pool1 = PWD2d(param_channels[0], param_channels[0] * 4)
        self.pool2 = PWD2d(param_channels[1], param_channels[1] * 4)
        self.pool3 = PWD2d(param_channels[2], param_channels[2] * 4)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up_8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.conv_init = nn.Conv2d(input_channels, param_channels[0], 1, 1)
        # --------------------
        # 特征编码层 
        # --------------------
        self.encoder_0 = PSAA(in_dim=param_channels[0], out_dim=param_channels[0], scale=self.psaa_scale)
        self.encoder_1 = PSAA(in_dim=param_channels[0] * 2, out_dim=param_channels[1], scale=self.psaa_scale)
        self.encoder_2 = PSAA(in_dim=param_channels[1] * 2, out_dim=param_channels[2], scale=self.psaa_scale)
        self.middle_layer = PSAA(in_dim=param_channels[2] * 2, out_dim=param_channels[3], scale=self.psaa_scale)
        # --------------------
        # 特征解码层 
        # --------------------
        self.psaa_m = PSAA(in_dim=param_channels[3], out_dim=param_channels[3], scale=self.psaa_scale)
        self.psaa_d2 = PSAA(in_dim=param_channels[2], out_dim=param_channels[2], scale=self.psaa_scale)
        self.psaa_d1 = PSAA(in_dim=param_channels[1], out_dim=param_channels[1], scale=self.psaa_scale)
        self.up_conv_3 = nn.Conv2d(param_channels[3], param_channels[2], 1, 1) 
        self.up_conv_2 = nn.Conv2d(param_channels[2], param_channels[1], 1, 1) 
        self.up_conv_1 = nn.Conv2d(param_channels[1], param_channels[0], 1, 1) 
        self.decoder_2 = CDFIM(channels=param_channels[2], out_channels=param_channels[2]) 
        self.decoder_1 = CDFIM(channels=param_channels[1], out_channels=param_channels[1])
        self.decoder_0 = CDFIM(channels=param_channels[0], out_channels=param_channels[0]) 
        # --------------------
        # 输出层 
        # --------------------
        self.output_0 = nn.Conv2d(param_channels[0], 1, 1)
        self.output_1 = nn.Conv2d(param_channels[1], 1, 1)
        self.output_2 = nn.Conv2d(param_channels[2], 1, 1)
        self.final = nn.Conv2d(3, 1, 3, 1, 1)

    def forward(self, x, tag):
        # --------------------
        # 特征编码 
        # --------------------
        x_e0 = self.encoder_0(self.conv_init(x))  # param_channels[0]---param_channels[0]
        x_e1 = self.encoder_1(self.pool1(x_e0))   # param_channels[0]*2---param_channels[1]
        x_e2 = self.encoder_2(self.pool2(x_e1))   # param_channels[1]*2---param_channels[2]
        x_m = self.middle_layer(self.pool3(x_e2)) # param_channels[2]*2---param_channels[3]

        # --------------------
        # 特征解码 
        # --------------------
        x_m_psaa = self.psaa_m(x_m)
        x_m_up = self.up(x_m_psaa)                  
        x_m_up = self.up_conv_3(x_m_up)      
        x_d2 = self.decoder_2([x_e2, x_m_up]) 
        
        x_d2_psaa = self.psaa_d2(x_d2)
        x_d2_up = self.up(x_d2_psaa)               
        x_d2_up = self.up_conv_2(x_d2_up)     
        x_d1 = self.decoder_1([x_e1, x_d2_up])
        
        x_d1_psaa = self.psaa_d1(x_d1)
        x_d1_up = self.up(x_d1_psaa)            
        x_d1_up = self.up_conv_1(x_d1_up)    
        x_d0 = self.decoder_0([x_e0, x_d1_up])
        # --------------------
        # 输出 
        # --------------------
        if tag:
            mask0 = self.output_0(x_d0)
            mask1 = self.output_1(x_d1)
            mask2 = self.output_2(x_d2)
            output = self.final(torch.cat([mask0, self.up(mask1), self.up_4(mask2)], dim=1))
            return [mask0, mask1, mask2], output
        else:
            output = self.output_0(x_d0)
            return [], output
# --------------------
# transformer层
# --------------------
class MLA(nn.Module):
    def __init__(self, channel_num=[16, 32, 64, 128], patchSize=[32, 16, 8, 4], layer_num=1, size=256):
        super().__init__()
        patchSize = [size // 8, size // 16, size // 32, size // 64]  
        overlap = [p // 2 for p in patchSize]  
        self.embeddings_1 = Channel_Embeddings(patchSize[0], in_channels=channel_num[0], overlap=overlap[0])
        self.embeddings_2 = Channel_Embeddings(patchSize[1], in_channels=channel_num[1], overlap=overlap[1])
        self.embeddings_3 = Channel_Embeddings(patchSize[2], in_channels=channel_num[2], overlap=overlap[2])
        self.embeddings_4 = Channel_Embeddings(patchSize[3], in_channels=channel_num[3], overlap=overlap[3])
        self.layer = nn.ModuleList()
        for _ in range(layer_num):
            layer = MLA_Block(channel_num, mode='kernel')
            self.layer.append(copy.deepcopy(layer))
        self.reconstruct_1 = Reconstruct(channel_num[0], channel_num[0], kernel_size=1)
        self.reconstruct_2 = Reconstruct(channel_num[1], channel_num[1], kernel_size=1)
        self.reconstruct_3 = Reconstruct(channel_num[2], channel_num[2], kernel_size=1)
        self.reconstruct_4 = Reconstruct(channel_num[3], channel_num[3], kernel_size=1)
    def forward(self, en1, en2, en3, en4):
        # 通道数不变，空间维度全部统一
        emb1 = self.embeddings_1(en1)
        emb2 = self.embeddings_2(en2)
        emb3 = self.embeddings_3(en3)
        emb4 = self.embeddings_4(en4)
        # 通道数不变，空间维度不变
        for layer_block in self.layer:
            emb1, emb2, emb3, emb4, sa_weight = layer_block(emb1, emb2, emb3, emb4)
        # 通道数不变，空间维度恢复原来大小
        org_size = [(en1.shape[2], en1.shape[3]), (en2.shape[2], en2.shape[3]), (en3.shape[2], en3.shape[3]), (en4.shape[2], en4.shape[3])]
        emb1 = self.reconstruct_1(emb1, size=org_size[0]) if emb1 is not None else None
        emb2 = self.reconstruct_2(emb2, size=org_size[1]) if emb2 is not None else None
        emb3 = self.reconstruct_3(emb3, size=org_size[2]) if emb3 is not None else None
        emb4 = self.reconstruct_4(emb4, size=org_size[3]) if emb4 is not None else None
        # 残差
        out1 = emb1 + en1 if en1 is not None else None
        out2 = emb2 + en2 if en2 is not None else None
        out3 = emb3 + en3 if en3 is not None else None
        out4 = emb4 + en4 if en4 is not None else None
        return out1, out2, out3, out4, sa_weight
# --------------------------------------------------------------------------------
# 补丁嵌入层（transformer预处理层）：经过这个层的特征图通道数不变，尺寸统一变为15×15 
# --------------------------------------------------------------------------------
class Channel_Embeddings(nn.Module):
    def __init__(self, patchsize, in_channels, overlap):
        super().__init__()
        # 50%重叠分块（stride=patchsize/2）：相邻补丁有一半像素重叠，能有效保留边界细节，让分块后的特征依然能衔接原始特征的空间连续性
        self.patch_embeddings = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=patchsize, stride=patchsize - overlap)
    def forward(self, x):
        if x is None:
            return None
        x = self.patch_embeddings(x)  
        return x
# -------------------------------------------------------------------------------------------
# 双注意力层（transformer主要处理层）：输入输出的张量形状完全一样，但必须保证输入的空间维度一样
# -------------------------------------------------------------------------------------------
class MLA_Block(nn.Module):
    def __init__(self, channel_num=[16, 32, 64, 128], mode='kernel'):
        super().__init__()
        self.msa = MSA(channel_num) 
        self.mca = MCA(channel_num, mode=mode)
        self.mca_norm1 = LayerNorm3d(channel_num[0], LayerNorm_type='WithBias')
        self.mca_norm2 = LayerNorm3d(channel_num[1], LayerNorm_type='WithBias')
        self.mca_norm3 = LayerNorm3d(channel_num[2], LayerNorm_type='WithBias')
        self.mca_norm4 = LayerNorm3d(channel_num[3], LayerNorm_type='WithBias')
    def forward(self, emb1, emb2, emb3, emb4):
        res1, res2, res3, res4 = emb1, emb2, emb3, emb4
        ca1, ca2, ca3, ca4 = self.mca(emb1, emb2, emb3, emb4)
        ca1 = ca1 + res1
        ca2 = ca2 + res2
        ca3 = ca3 + res3
        ca4 = ca4 + res4
        ca1 = self.mca_norm1(ca1) if ca1 is not None else None
        ca2 = self.mca_norm2(ca2) if ca2 is not None else None
        ca3 = self.mca_norm3(ca3) if ca3 is not None else None
        ca4 = self.mca_norm4(ca4) if ca4 is not None else None
        sa1, sa2, sa3, sa4, sa_weight = self.msa(ca1, ca2, ca3, ca4)
        return sa1, sa2, sa3, sa4, sa_weight
# ---------------------------------
# 上采样层（transformer恢复分辨率层）
# ---------------------------------
class Reconstruct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(Reconstruct, self).__init__()
        if kernel_size == 3:
            padding = 1
        else:
            padding = 0
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
    def forward(self, x, size=None):
        if x is None:
            return None
        if size is not None:
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        out = self.conv(x)
        out = self.norm(out)
        out = self.activation(out)
        return out
# ----------------------------------------------------------------------
# transformer——2：输入输出的张量形状完全一样，但必须保证输入的空间维度一样
# ----------------------------------------------------------------------
class MSA(nn.Module):
    def __init__(self, channel_num=[16, 32, 64, 128]):  # sum[16, 32, 64, 128, 256]
        super().__init__()
        self.channel_size = channel_num[0] + channel_num[1] + channel_num[2] + channel_num[3]  # 240
        self.conv_emb = nn.Conv2d(self.channel_size, self.channel_size // 8, 1, 1, padding='same')
        self.emb_norm = nn.BatchNorm2d(self.channel_size // 8)
        self.Conv_1 = nn.Sequential(
            nn.Conv2d(channel_num[3], channel_num[3] // 8, 1, 1, padding='same'), 
            nn.BatchNorm2d(channel_num[3] // 8),
            nn.ReLU())
        self.Conv_3 = nn.Sequential(
            nn.Conv2d(channel_num[2], channel_num[2], 3, 1, padding='same', groups=channel_num[2]),
            nn.Conv2d(channel_num[2], channel_num[2] // 8, 1, 1, padding='same'),
            nn.BatchNorm2d(channel_num[2] // 8),
            nn.ReLU())
        self.Conv_5 = nn.Sequential(
            nn.Conv2d(channel_num[1], channel_num[1], 5, 1, padding='same', groups=channel_num[1]),
            nn.Conv2d(channel_num[1], channel_num[1] // 8, 1, 1, padding='same'),
            nn.BatchNorm2d(channel_num[1] // 8),
            nn.ReLU())
        self.Conv_7 = nn.Sequential(
            nn.Conv2d(channel_num[0], channel_num[0], 7, 1, padding='same', groups=channel_num[0]),
            nn.Conv2d(channel_num[0], channel_num[0] // 8, 1, 1, padding='same'),
            nn.BatchNorm2d(channel_num[0] // 8),
            nn.ReLU())
        self.se = SE_Block(self.channel_size // 8 * 2, ratio=10)  # 5, 10
        self.final_Conv = nn.Conv2d(self.channel_size // 8 * 2, 1, 1, 1, padding='same')
        self.sig = nn.Sigmoid()
    def forward(self, emb1, emb2, emb3, emb4):
        emb = torch.cat([emb1, emb2, emb3, emb4], dim=1)
        emb = self.conv_emb(emb)
        emb = self.emb_norm(emb)
        emb_1 = self.Conv_7(emb1)
        emb_3 = self.Conv_5(emb2)
        emb_5 = self.Conv_3(emb3)
        emb_7 = self.Conv_1(emb4)
        sa = self.final_Conv(self.se(torch.cat([emb_1, emb_3, emb_5, emb_7, emb], dim=1)))
        sa = self.sig(sa)
        emb_1 = sa * emb1
        emb_2 = sa * emb2
        emb_3 = sa * emb3
        emb_4 = sa * emb4
        emb_1 = emb_1 + emb1
        emb_2 = emb_2 + emb2
        emb_3 = emb_3 + emb3
        emb_4 = emb_4 + emb4
        return emb_1, emb_2, emb_3, emb_4, sa
# ----------------------------------------------------------------------
# transformer——1：输入输出的张量形状完全一样，但必须保证输入的空间维度一样
# ----------------------------------------------------------------------
class MCA(nn.Module):
    def __init__(self, channel_num=[16, 32, 64, 128], mode='kernel'):
        super().__init__()
        self.mode = mode
        self.channel_size = channel_num[0] + channel_num[1] + channel_num[2] + channel_num[3]
        self.attn_norm1 = LayerNorm3d(channel_num[0], LayerNorm_type='WithBias')
        self.attn_norm2 = LayerNorm3d(channel_num[1], LayerNorm_type='WithBias')
        self.attn_norm3 = LayerNorm3d(channel_num[2], LayerNorm_type='WithBias')
        self.attn_norm4 = LayerNorm3d(channel_num[3], LayerNorm_type='WithBias')
        self.attn_norm = LayerNorm3d(self.channel_size, LayerNorm_type='WithBias')
        if self.mode == 'kernel':
            self.q1_Conv = nn.Conv2d(channel_num[0], channel_num[0], 1, 1)
            self.k1_Conv = nn.Conv2d(self.channel_size, channel_num[0], 1, 1)
            self.v1_Conv = nn.Conv2d(self.channel_size, channel_num[0], 1, 1)
            self.q2_Conv = nn.Conv2d(channel_num[1], channel_num[1], 1, 1)
            self.k2_Conv = nn.Conv2d(self.channel_size, channel_num[1], 1, 1)
            self.v2_Conv = nn.Conv2d(self.channel_size, channel_num[1], 1, 1)
            self.q3_Conv = nn.Conv2d(channel_num[2], channel_num[2], 1, 1)
            self.k3_Conv = nn.Conv2d(self.channel_size, channel_num[2], 1, 1)
            self.v3_Conv = nn.Conv2d(self.channel_size, channel_num[2], 1, 1)
            self.q4_Conv = nn.Conv2d(channel_num[3], channel_num[3], 1, 1)
            self.k4_Conv = nn.Conv2d(self.channel_size, channel_num[3], 1, 1)
            self.v4_Conv = nn.Conv2d(self.channel_size, channel_num[3], 1, 1)
            self.out_Conv1 = nn.Conv2d(channel_num[0], channel_num[0], kernel_size=1, bias=False)
            self.out_Conv2 = nn.Conv2d(channel_num[1], channel_num[1], kernel_size=1, bias=False)
            self.out_Conv3 = nn.Conv2d(channel_num[2], channel_num[2], kernel_size=1, bias=False)
            self.out_Conv4 = nn.Conv2d(channel_num[3], channel_num[3], kernel_size=1, bias=False)
            self.softmax = nn.Softmax(dim=1)
        self.ffn_norm1 = LayerNorm3d(channel_num[0], LayerNorm_type='WithBias')
        self.ffn_norm2 = LayerNorm3d(channel_num[1], LayerNorm_type='WithBias')
        self.ffn_norm3 = LayerNorm3d(channel_num[2], LayerNorm_type='WithBias')
        self.ffn_norm4 = LayerNorm3d(channel_num[3], LayerNorm_type='WithBias')
        self.ffn1 = FeedForward(channel_num[0], ffn_expansion_factor=2.66, bias=False)
        self.ffn2 = FeedForward(channel_num[1], ffn_expansion_factor=2.66, bias=False)
        self.ffn3 = FeedForward(channel_num[2], ffn_expansion_factor=2.66, bias=False)
        self.ffn4 = FeedForward(channel_num[3], ffn_expansion_factor=2.66, bias=False)
    def kernel_similarity(self, Gq, Gk, sigma=None):
        assert Gq.shape == Gk.shape
        diff = Gq - Gk
        if sigma is None:
            sigma = torch.std(diff, dim=2).unsqueeze(-1)
        distance = torch.norm(diff, p=2, dim=2).unsqueeze(-1)      # 欧氏距离
        similarity = torch.exp(-distance ** 2 / (2 * sigma ** 2))  # GUSSIAN KERNEL
        return similarity
    def forward(self, emb1, emb2, emb3, emb4):
        b, c, h, w = emb1.shape
        emb_all = torch.cat([emb1, emb2, emb3, emb4], dim=1)
        emb1_norm = self.attn_norm1(emb1) if emb1 is not None else None
        emb2_norm = self.attn_norm2(emb2) if emb2 is not None else None
        emb3_norm = self.attn_norm3(emb3) if emb3 is not None else None
        emb4_norm = self.attn_norm4(emb4) if emb4 is not None else None
        emb_all = self.attn_norm(emb_all)
        if self.mode == 'kernel':
            emb1_gq = self.q1_Conv(emb1_norm)
            emb_all_gk1 = self.k1_Conv(emb_all)
            emb_all_gv1 = self.v1_Conv(emb_all)
            emb1_gq = rearrange(emb1_gq, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gk1 = rearrange(emb_all_gk1, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gv1 = rearrange(emb_all_gv1, 'b c h w -> b c (h w)', h=h, w=w)
            emb1_gq, emb_all_gk1 = (F.normalize(emb1_gq, dim=-1), F.normalize(emb_all_gk1, dim=-1))

            emb2_gq = self.q2_Conv(emb2_norm)
            emb_all_gk2 = self.k2_Conv(emb_all)
            emb_all_gv2 = self.v2_Conv(emb_all)
            emb2_gq = rearrange(emb2_gq, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gk2 = rearrange(emb_all_gk2, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gv2 = rearrange(emb_all_gv2, 'b c h w -> b c (h w)', h=h, w=w)
            emb2_gq, emb_all_gk2 = (F.normalize(emb2_gq, dim=-1), F.normalize(emb_all_gk2, dim=-1))

            emb3_gq = self.q3_Conv(emb3_norm)
            emb_all_gk3 = self.k3_Conv(emb_all)
            emb_all_gv3 = self.v3_Conv(emb_all)
            emb3_gq = rearrange(emb3_gq, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gk3 = rearrange(emb_all_gk3, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gv3 = rearrange(emb_all_gv3, 'b c h w -> b c (h w)', h=h, w=w)
            emb3_gq, emb_all_gk3 = (F.normalize(emb3_gq, dim=-1), F.normalize(emb_all_gk3, dim=-1))

            emb4_gq = self.q4_Conv(emb4_norm)
            emb_all_gk4 = self.k4_Conv(emb_all)
            emb_all_gv4 = self.v4_Conv(emb_all)
            emb4_gq = rearrange(emb4_gq, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gk4 = rearrange(emb_all_gk4, 'b c h w -> b c (h w)', h=h, w=w)
            emb_all_gv4 = rearrange(emb_all_gv4, 'b c h w -> b c (h w)', h=h, w=w)
            emb4_gq, emb_all_gk4 = (F.normalize(emb4_gq, dim=-1), F.normalize(emb_all_gk4, dim=-1))

            sim1 = self.kernel_similarity(emb1_gq, emb_all_gk1)
            sim2 = self.kernel_similarity(emb2_gq, emb_all_gk2)
            sim3 = self.kernel_similarity(emb3_gq, emb_all_gk3)
            sim4 = self.kernel_similarity(emb4_gq, emb_all_gk4)

            sim1, sim2, sim3, sim4 = self.softmax(sim1), self.softmax(sim2), self.softmax(sim3), self.softmax(sim4)

            out1 = sim1 * emb_all_gv1
            out2 = sim2 * emb_all_gv2
            out3 = sim3 * emb_all_gv3
            out4 = sim4 * emb_all_gv4

            out1 = rearrange(out1, 'b c (h w) -> b c h w', h=h, w=w)
            out2 = rearrange(out2, 'b c (h w) -> b c h w', h=h, w=w)
            out3 = rearrange(out3, 'b c (h w) -> b c h w', h=h, w=w)
            out4 = rearrange(out4, 'b c (h w) -> b c h w', h=h, w=w)

            att_out1 = self.out_Conv1(out1)
            att_out2 = self.out_Conv2(out2)
            att_out3 = self.out_Conv3(out3)
            att_out4 = self.out_Conv4(out4)

            att_out1 = att_out1 + emb1 if emb1 is not None else None
            att_out2 = att_out2 + emb2 if emb2 is not None else None
            att_out3 = att_out3 + emb3 if emb3 is not None else None
            att_out4 = att_out4 + emb4 if emb4 is not None else None

            res1 = att_out1
            res2 = att_out2
            res3 = att_out3
            res4 = att_out4
            x1 = self.ffn_norm1(res1) if emb1 is not None else None
            x2 = self.ffn_norm2(res2) if emb2 is not None else None
            x3 = self.ffn_norm3(res3) if emb3 is not None else None
            x4 = self.ffn_norm4(res4) if emb4 is not None else None
            x1 = self.ffn1(x1) if emb1 is not None else None
            x2 = self.ffn2(x2) if emb2 is not None else None
            x3 = self.ffn3(x3) if emb3 is not None else None
            x4 = self.ffn4(x4) if emb4 is not None else None
            x1 = x1 + res1 if emb1 is not None else None
            x2 = x2 + res2 if emb2 is not None else None
            x3 = x3 + res3 if emb3 is not None else None
            x4 = x4 + res4 if emb4 is not None else None
            return x1, x2, x3, x4
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.layer_norm1 = LayerNorm3d(hidden_features * 2, LayerNorm_type='WithBias')
        self.act = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features * 2, dim, kernel_size=1, bias=bias)
    def forward(self, x):
        x = self.project_in(x)
        x = self.layer_norm1(x)
        x = self.act(x)
        x = self.project_out(x)
        return x
class SE_Block(nn.Module):
    def __init__(self, inchannel, ratio=16):
        super(SE_Block, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(inchannel, inchannel // ratio, bias=False), nn.ReLU(), nn.Linear(inchannel // ratio, inchannel, bias=False), nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.size()
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
class LayerNorm3d(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm3d, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)
    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
# ------------------------------------------------------
# 轻量级和标准版层归一化，用来提升模型训练稳定性，加速收敛
# ------------------------------------------------------
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape
    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
