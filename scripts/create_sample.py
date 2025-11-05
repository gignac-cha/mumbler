# scripts/create_sample.py

import os
import google.generativeai as genai
from dotenv import load_dotenv
from pathlib import Path

# .env 파일에서 환경 변수 로드
load_dotenv()

# 절대 경로를 사용하도록 보장
PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "sample_hq.wav"

# 생성할 텍스트 (감정과 맥락 강조)
TEXT_TO_SYNTHESIZE = (
    "이것은 감정과 맥락이 중요한 테스트용 고음질 원본 음성입니다. "
    "저의 목소리 톤이 아니라, 제가 말하는 내용의 길이, 호흡, 그리고 발음이 "
    "정확하게 복원되어야 합니다."
)

def create_sample_audio():
    """
    Gemini API를 사용하여 고음질 샘플 오디오 파일을 생성합니다.
    """
    print("Gemini API를 사용하여 샘플 오디오 생성을 시작합니다...")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("오류: GEMINI_API_KEY 환경 변수가 설정되지 않았습니다.")
        print("'.env' 파일을 확인하고 'YOUR_API_KEY_HERE'를 실제 키로 변경하세요.")
        return

    try:
        genai.configure(api_key=api_key)

        # PRD 요구사항에 따라 "Gemini TTS" 기능을 사용한다고 가정합니다.
        # 참고: 이 API는 예시이며, 실제 google-generativeai 패키지의
        # 사용 가능한 모델 목록(예: 'models/text-to-speech-1')을 확인해야 할 수 있습니다.

        # (가상) TTS 모델 초기화
        # 실제 사용 가능한 모델명은 웹 검색을 통해 확인해야 합니다.
        print("TTS 모델을 찾고 있습니다 (예: 'models/text-to-speech')...")

        # --- (가상) API 호출 ---
        # 실제 API가 다르다면 이 부분을 수정해야 합니다.
        # response = genai.text_to_speech(
        #     model='models/text-to-speech-pro', # (가상의 모델명)
        #     text=TEXT_TO_SYNTHESIZE,
        #     voice_settings={
        #         'language_code': 'ko-KR',
        #         'voice_name': 'ko-KR-Standard-C', # (가상의 음성명)
        #     },
        #     audio_config={
        #         'audio_encoding': 'LINEAR16', # WAV
        #         'sample_rate_hertz': 44100
        #     }
        # )
        # audio_content = response.audio_content
        # --- --- --- --- ---

        # [임시 조치]
        # 'google-generativeai'에 공식 TTS가 아직 없다면,
        # 개발자는 'google-cloud-texttospeech' 라이브러리로 대체해야 합니다.
        # 지금은 이 스크립트가 실행 불가능한 환경이므로 플레이스홀더로 둡니다.

        print(f"'{TEXT_TO_SYNTHESIZE}'")
        print("경고: 'google-generativeai' 패키지의 실제 TTS API를 찾을 수 없습니다.")
        print("      이 스크립트(scripts/create_sample.py)는 플레이스홀더입니다.")
        print("      개발자는 'google-cloud-texttospeech' 라이브러리를 사용하여")
        print(f"      위 텍스트를 {OUTPUT_FILE} 경로에 wav 파일로 저장하는 로직을 직접 구현해야 합니다.")

        # 임시로 빈 디렉터리만 생성
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # (임시) 빈 파일 생성으로 구조만 잡음
        # with open(OUTPUT_FILE, 'wb') as f:
        #     f.write(b"") # 빈 파일

        print(f"알림: {OUTPUT_FILE} (또는 data/raw) 디렉터리가 준비되었습니다.")
        print("      개발자는 이 경로에 수동으로 고음질 샘플 wav 파일을 위치시켜야 합니다.")

    except Exception as e:
        print(f"오디오 생성 중 오류 발생: {e}")
        print("Gemini API 키 또는 설치된 'google-generativeai' 라이브러리 버전을 확인하세요.")

if __name__ == "__main__":
    create_sample_audio()
