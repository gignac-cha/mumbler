# src/damage.py

import torch
import torchaudio
import torchaudio.functional as F
from pathlib import Path

# 원본 샘플 레이트 (Gemini TTS가 생성했다고 가정)
ORIGINAL_SAMPLE_RATE = 44100
# 손상된 오디오의 타겟 샘플 레이트
TARGET_SAMPLE_RATE = 8000

def apply_damage(input_path: Path, output_path: Path):
    """
    고음질 오디오 파일을 로드하여 의도적으로 손상시킵니다.
    (리샘플링 및 저역 통과 필터 적용)
    """
    if not input_path.exists():
        print(f"오류: 원본 파일({input_path})을 찾을 수 없습니다.")
        print("pnpm run create:sample' 또는 수동으로 파일을 배치했는지 확인하세요.")
        return

    print(f"오디오 손상 작업 시작: {input_path}")

    try:
        waveform, sr = torchaudio.load(str(input_path))

        # 1. 채널이 2개 이상이면 1개(모노)로 축소
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 2. 원본 샘플 레이트가 다르면 리샘플링
        if sr != ORIGINAL_SAMPLE_RATE:
            print(f"경고: 원본 샘플 레이트({sr})가 예상({ORIGINAL_SAMPLE_RATE})과 다릅니다.")
            # 그럼에도 불구하고 리샘플링 강행
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=ORIGINAL_SAMPLE_RATE)
            waveform = resampler(waveform)

        # 3. 핵심 손상: 낮은 샘플 레이트로 리샘플링 (정보 손실)
        resampler_down = torchaudio.transforms.Resample(
            orig_freq=ORIGINAL_SAMPLE_RATE,
            new_freq=TARGET_SAMPLE_RATE
        )
        waveform_damaged = resampler_down(waveform)

        # (선택적) 4. 노이즈 추가 또는 필터링 (여기서는 리샘플링만으로 충분한 손상)

        # 5. 저장
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(
            str(output_path),
            waveform_damaged,
            TARGET_SAMPLE_RATE
        )

        print(f"손상된 파일 저장 완료: {output_path} (SR: {TARGET_SAMPLE_RATE}Hz)")

    except Exception as e:
        print(f"오디오 손상 중 오류 발생: {e}")
