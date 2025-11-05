# src/model.py

import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """(Convolution -> BN -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with MaxPool then ConvBlock"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            ConvBlock(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then ConvBlock"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 1D에서는 ConvTranspose1d 사용
        self.up = nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels) # Skip connection 포함

    def forward(self, x1, x2):
        # x1: Upsampling할 피처, x2: Skip connection 피처
        x1 = self.up(x1)

        # 입력 크기 불일치 처리 (패딩 차이)
        diff = x2.size()[2] - x1.size()[2]
        x1 = nn.functional.pad(x1, [diff // 2, diff - diff // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class SpeechRestorationModel(nn.Module):
    """
    1D U-Net (Wave-U-Net 유사) 아키텍처.
    raw waveform (비트 단위)을 직접 처리하기 위한 스켈레톤.
    """
    def __init__(self, n_channels=1, n_classes=1):
        super(SpeechRestorationModel, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Encoder
        self.inc = ConvBlock(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        # Decoder
        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)

        # Output
        self.outc = nn.Conv1d(64, n_classes, kernel_size=1)
        self.tanh = nn.Tanh() # Waveform 출력을 -1 ~ 1 사이로 정규화

    def forward(self, x):
        # x: (Batch, Channels=1, Length)

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Decoder
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        logits = self.outc(x)
        return self.tanh(logits) # 원본과 동일한 스케일의 waveform 반환
