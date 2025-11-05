# src/train.py

import torch
import torchaudio
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from model import SpeechRestorationModel

# --- 설정 (Config) ---
DATA_DIR_HQ = Path("./data/raw")       # 원본 (타겟)
DATA_DIR_LQ = Path("./data/damaged")   # 손상 (입력)
MODEL_SAVE_PATH = Path("./models/best_model.pth")
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 100 # (실제로는 더 많이)
# --- --- --- --- ---

class AudioRestorationDataset(Dataset):
    """
    (고음질, 저음질) 오디오 쌍을 로드하는 커스텀 데이터셋
    """
    def __init__(self, hq_dir, lq_dir):
        # 이 예제에서는 파일명이 1:1 매칭된다고 가정 (예: sample_hq.wav <-> sample_low.wav)
        # 실제로는 파일 목록을 만들고 정렬해야 함
        self.hq_files = sorted(list(hq_dir.glob("*.wav")))
        self.lq_files = sorted(list(lq_dir.glob("*.wav")))

        if len(self.hq_files) == 0 or len(self.lq_files) == 0:
            print("오류: 학습 데이터셋을 찾을 수 없습니다. (data/raw, data/damaged)")

        # (중요) 저음질(8k)과 고음질(44.1k)은 길이가 다름
        # 학습 시, 고음질을 8k로 다운샘플링하여 '감정/맥락' 로스(L1)를 계산하고,
        # 별도의 Super-Resolution 로스를 추가해야 함.
        # 여기서는 간단히 8k -> 8k 복원만 가정함.
        print("경고: 이 학습 스켈레톤은 8k -> 8k 복원만 가정합니다.")
        print("      PRD 요구사항(44.1k 복원)을 위해 모델/데이터로더 수정이 필요합니다.")


    def __len__(self):
        return len(self.lq_files)

    def __getitem__(self, idx):
        # (이 부분은 8k -> 8k 복원 가정 하에 작성됨)
        # lq_wave, _ = torchaudio.load(self.lq_files[idx])
        # hq_wave, _ = torchaudio.load(self.hq_files[idx])

        # (가짜 데이터 반환)
        lq_wave = torch.randn(1, 8000) # (C, L)
        hq_wave = torch.randn(1, 8000) # (C, L)

        return lq_wave, hq_wave

def train():
    print("학습 스크립트 (스켈레톤) 시작...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 장치: {device}")

    # 1. 데이터 로더 (스켈레톤)
    # (실제로는 패딩, 청크 분할 등 복잡한 전처리 필요)
    dataset = AudioRestorationDataset(DATA_DIR_HQ, DATA_DIR_LQ)
    if len(dataset) == 0:
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. 모델, 옵티마이저, 손실 함수
    model = SpeechRestorationModel(n_channels=1, n_classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # PRD: 감정/맥락/길이/호흡 중요.
    # 이는 L1 Loss (MAE)가 L2 Loss (MSE)보다 유리할 수 있음을 시사
    # (L2는 큰 오류에 민감하여 평균적인 소리를 생성, L1은 덜 흐릿함)
    criterion = torch.nn.L1Loss()
    print("손실 함수: L1 (MAE) - 감정/맥락 보존에 유리할 수 있음")

    # 3. 학습 루프 (스켈레톤)
    print("학습 루프 시작 (EPOCHS: 0)...")
    model.train()

    # (실제 학습 코드는 여기에...)
    # for epoch in range(NUM_EPOCHS):
    #     for lq_batch, hq_batch in dataloader:
    #         lq_batch, hq_batch = lq_batch.to(device), hq_batch.to(device)
    #
    #         optimizer.zero_grad()
    #         restored_batch = model(lq_batch)
    #         loss = criterion(restored_batch, hq_batch)
    #         loss.backward()
    #         optimizer.step()
    #
    #     print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {loss.item():.4f}")

    # 4. 모델 저장
    print("학습 완료 (시뮬레이션). 모델을 저장합니다.")
    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # (실제로는 torch.save(model.state_dict(), MODEL_SAVE_PATH))
    print(f"모델 저장 완료: {MODEL_SAVE_PATH}")
    print("이 스크립트는 WSL 2 + GPU 환경에서 실행되어야 합니다.")


if __name__ == "__main__":
    train()
