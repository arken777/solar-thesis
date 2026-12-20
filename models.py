"""porównywane architektury, każda przyjmuje te same wejścia:
frames (B,F,3,H,W), tel (B,F,T), geo (B,G)  ->  k (B,)
"""
import torch
import torch.nn as nn
import torchvision


def _mlp(i, h, o, p=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(inplace=True), nn.Dropout(p), nn.Linear(h, o))


class SunsetCNN(nn.Module):
    """Model 1: mała sieć w stylu SUNSET (Sun, Venugopal, Brandt 2019)."""

    def __init__(self, frames, tel_dim, geo_dim, img_size=64, dense=1024, dropout=0.4):
        super().__init__()
        c = 3 * frames
        self.conv = nn.Sequential(
            nn.Conv2d(c, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(16),  # przy 64x64 nic nie zmienia, przy 128x128 trzyma stały rozmiar
        )
        flat = 48 * 16 * 16
        self.head = nn.Sequential(
            nn.Linear(flat + frames * tel_dim + geo_dim, dense), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(dense, dense), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(dense, 1),
        )

    def forward(self, frames, tel, geo):
        b, f, c, h, w = frames.shape
        x = self.conv(frames.reshape(b, f * c, h, w)).flatten(1)
        x = torch.cat([x, tel.flatten(1), geo], 1)
        return self.head(x).squeeze(1)


class StackedBackbone(nn.Module):
    """Model 2: pretrenowany backbone (ResNet-18 / MobileNetV3)"""

    def __init__(self, frames, tel_dim, geo_dim, backbone="resnet18", pretrained=True, dropout=0.2):
        super().__init__()
        c = 3 * frames
        if backbone == "resnet18":
            net = torchvision.models.resnet18(weights="DEFAULT" if pretrained else None)
            old = net.conv1
            net.conv1 = nn.Conv2d(c, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            self._init_first(net.conv1, old, frames)
            feat = net.fc.in_features
            net.fc = nn.Identity()
        elif backbone in ("mobilenet_v3_small", "mobilenet_v3_large"):
            fn = getattr(torchvision.models, backbone)
            net = fn(weights="DEFAULT" if pretrained else None)
            old = net.features[0][0]
            new = nn.Conv2d(c, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            self._init_first(new, old, frames)
            net.features[0][0] = new
            feat = net.classifier[0].in_features
            net.classifier = nn.Identity()
        else:
            raise ValueError(backbone)
        self.backbone = net
        self.tel = _mlp(frames * tel_dim + geo_dim, 128, 64)
        self.head = nn.Sequential(nn.Linear(feat + 64, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(256, 1))

    @staticmethod
    def _init_first(new, old, frames):
        with torch.no_grad():
            new.weight.copy_(old.weight.repeat(1, frames, 1, 1) / frames)

    def forward(self, frames, tel, geo):
        b, f, c, h, w = frames.shape
        x = self.backbone(frames.reshape(b, f * c, h, w))
        t = self.tel(torch.cat([tel.flatten(1), geo], 1))
        return self.head(torch.cat([x, t], 1)).squeeze(1)


class CNNLSTM(nn.Module):
    """Model 3: CNN+LSTM"""

    def __init__(self, frames, tel_dim, geo_dim, emb=128, hidden=128, layers=2, dropout=0.2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.encoder = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                     block(32, 64), block(64, 128),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, emb),
                                     nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(emb + tel_dim, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = _mlp(hidden + geo_dim, 64, 1, dropout)

    def forward(self, frames, tel, geo):
        b, f, c, h, w = frames.shape
        e = self.encoder(frames.reshape(b * f, c, h, w)).reshape(b, f, -1)
        out, _ = self.lstm(torch.cat([e, tel], 2))
        return self.head(torch.cat([out[:, -1], geo], 1)).squeeze(1)


class PersistenceResidual(nn.Module):
    """model uczy się poprawki do smart persistence: k(t+h) = k(t) + f(x)."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        last = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, frames, tel, geo):
        return self.net(frames, tel, geo) + tel[:, -1, 0]


MODELS = ["sunset", "resnet18", "mobilenet_v3_small", "mobilenet_v3_large", "cnn_lstm"]


def build_model(name, frames, tel_dim, geo_dim, img_size=64, pretrained=True, residual=False):
    if name == "sunset":
        net = SunsetCNN(frames, tel_dim, geo_dim, img_size)
    elif name in ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large"):
        net = StackedBackbone(frames, tel_dim, geo_dim, name, pretrained)
    elif name == "cnn_lstm":
        net = CNNLSTM(frames, tel_dim, geo_dim)
    else:
        raise ValueError(f"Nieznany model {name}, dostępne: {MODELS}")
    return PersistenceResidual(net) if residual else net
