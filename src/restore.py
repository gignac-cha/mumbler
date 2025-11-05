# src/restore.py

import torch
import torchaudio
from pathlib import Path
from model import SpeechRestorationModel

# 손상된 오디오의 샘플 레이트 (damage.py와 일치)
INPUT_SAMPLE_RATE = 8000
# 복원할 오디오의 타겟 샘플 레이트 (원본과 일치)
TARGET_SAMPLE_RATE = 44100

def apply_restore(input_path: Path, output_path: Path, model_path: Path):
    """
    손상된 오디오 파일(.wav)을 로드하고,
    학습된 딥러닝 모델을 사용하여 복원합니다.
    """
    if not input_path.exists():
        print(f"오류: 손상된 파일({input_path})을 찾을 수 없습니다.")
        return
    if not model_path.exists():
        print(f"오류: 모델 파일({model_path})을 찾을 수 없습니다.")
        print("WSL 2 환경에서 'src/train.py'를 실행하여 모델을 먼저 학습해야 합니다.")
        return

    print(f"오디오 복원 작업 시작: {input_path}")

    # 0. 장치 설정 (WSL 2의 GPU 사용을 가정)
    # (Claude Code Web에서는 실행되지 않지만, 최종 환경을 위해 코드 작성)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 장치: {device}")

    try:
        # 1. 모델 로드
        print("모델 로드 중...")
        model = SpeechRestorationModel(n_channels=1, n_classes=1)
        model.load_state_dict(torch.load(str(model_path), map_location=device))
        model.to(device)
        model.eval() # 추론 모드

        # 2. 손상된 오디오 로드
        waveform, sr = torchaudio.load(str(input_path))

        if sr != INPUT_SAMPLE_RATE:
            print(f"경고: 입력 샘플 레이트({sr})가 예상({INPUT_SAMPLE_RATE})과 다릅니다.")

        # 모노 및 배치 차원 추가 (B, C, L)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        waveform = waveform.unsqueeze(0).to(device) # (1, 1, Length)

        # 3. 모델 추론 (실행 환경에서)
        print("모델 추론 중...")
        with torch.no_grad():
            # (중요) 모델은 입력과 동일한 길이의 출력을 생성하도록 설계됨
            restored_waveform = model(waveform)

        # (중요) 실제로는 모델이 8k -> 44.1k 업샘플링을 하도록 설계해야 함
        # 위 U-Net 모델은 8k -> 8k 복원만 수행함.
        # PRD의 '길이, 호흡' 복원을 위해서는 8k -> 44.1k Super-Resolution이 필요.
        # 여기서는 임시로 8k로 복원된 것을 44.1k로 리샘플링합니다.

        print("결과 리샘플링 중 (8k -> 44.1k)...")
        resampler_up = torchaudio.transforms.Resample(
            orig_freq=INPUT_SAMPLE_RATE,
            new_freq=TARGET_SAMPLE_RATE
        )
        restored_waveform = resampler_up(restored_waveform.cpu().squeeze(0)) # (1, L)

        # 4. 저장
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(
            str(output_path),
            restored_waveform,
            TARGET_SAMPLE_RATE
        )

        print(f"복원된 파일 저장 완료: {output_path} (SR: {TARGET_SAMPLE_RATE}Hz)")

    except Exception as e:
        print(f"오디오 복원 중 오류 발생: {e}")
