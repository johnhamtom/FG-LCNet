import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F

try:
    from .hybrid_attention_module import ResidualHybridAttentionBlock
except ImportError:
    from hybrid_attention_module import ResidualHybridAttentionBlock

__all__ = ['Stage2HybridAttentionDensityNetwork', 'build_stage2_hybrid_attention_density_network']
model_urls = {
    'vgg19': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
}

class Stage2HybridAttentionDensityNetwork(nn.Module):
    def __init__(self, features, down=8, o_cn=1, final='abs'):
        super(Stage2HybridAttentionDensityNetwork, self).__init__()
        self.down = down
        self.final = final
        self.hybrid_attention_1 = ResidualHybridAttentionBlock(inplanes = 512)
        self.hybrid_attention_2 = ResidualHybridAttentionBlock(inplanes = 512)
        self.hybrid_attention_3 = ResidualHybridAttentionBlock(inplanes = 512)

        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, o_cn, 1)
        )
        # Tried zero initialization before; the current default is one.
        self.Gloss_var = nn.Parameter(torch.tensor(1, dtype=torch.float))
        self.consist_var = nn.Parameter(torch.tensor(1, dtype=torch.float))

        self._initialize_weights()
        self.features = features

    def forward(self, x):
        x = self.features(x)

        if self.down < 16:
            x = F.interpolate(x, scale_factor=2)

        x = self.hybrid_attention_1(x)
        x = self.hybrid_attention_2(x)
        x = self.hybrid_attention_3(x)

        x = self.reg_layer(x)
        if self.final == 'abs':
            x = torch.abs(x)
        elif self.final == 'relu':
            x = torch.relu(x)


        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def get_loss_params(self) -> (nn.Parameter, nn.Parameter):
        """Returns sem_log_var, inst_log_var, depth_log_var"""
        return self.Gloss_var, self.consist_var

def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    if dilation:
        d_rate = 2
    else:
        d_rate = 1
    layers = []
    # in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            # conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate,dilation = d_rate)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

cfg = {
    'C': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512],    
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],    
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512],
    'F': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512]
}

def build_stage2_hybrid_attention_density_network(down=8, bn=False, o_cn=1, final='abs', pretrained=True, pretrained_path=None):
    """Build Stage-2 Hybrid-Attention Density Network with a VGG19 backbone."""
    model = Stage2HybridAttentionDensityNetwork(make_layers(cfg['E'], batch_norm=bn), down=down, o_cn=o_cn, final=final)
    if pretrained_path:
        state_dict = torch.load(pretrained_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    elif pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['vgg19']), strict=False)
    return model


if __name__ == "__main__":
    import time
    import torch

    # -------- config --------
    IMG_SIZE = 512
    WARMUP_ITERS = 20
    TEST_ITERS = 100

    # -------- device --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # speedup for fixed input size

    # -------- build model --------
    model = build_stage2_hybrid_attention_density_network()
    model = model.to(device).eval()

    # -------- params --------
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # -------- dummy input --------
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)

    # -------- warmup --------
    with torch.inference_mode():
        for _ in range(WARMUP_ITERS):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # -------- timing --------
    with torch.inference_mode():
        if device.type == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            starter.record()
            for _ in range(TEST_ITERS):
                _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            total_ms = starter.elapsed_time(ender)  # milliseconds
            latency_ms = total_ms / TEST_ITERS
        else:
            t0 = time.perf_counter()
            for _ in range(TEST_ITERS):
                _ = model(x)
            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0 / TEST_ITERS

    fps = 1000.0 / latency_ms

    print(f"[Device] {device}")
    print(f"[Input]  1x3x{IMG_SIZE}x{IMG_SIZE}")
    print(f"Params (M) ↓ : {params_m:.3f}")
    print(f"Latency (ms/img) ↓ : {latency_ms:.3f}")
    print(f"FPS ↑ : {fps:.2f}")
