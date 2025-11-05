# src/main.py

import typer
from pathlib import Path
from typing_extensions import Annotated

# 내부 모듈 임포트
from damage import apply_damage
from restore import apply_restore

app = typer.Typer(
    help="음성 품질 복원 딥러닝 프로젝트 CLI",
    add_completion=False
)

@app.command(help="고음질 원본 오디오를 저음질로 손상시킵니다.")
def damage(
    input_path: Annotated[Path, typer.Option(
        help="고음질 원본 .wav 파일 경로",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True
    )],
    output_path: Annotated[Path, typer.Option(
        help="저장할 저음질 .wav 파일 경로"
    )]
):
    """
    고음질 원본 오디오를 저음질로 손상시킵니다.
    """
    typer.echo(f"파일 손상 시작: {input_path.name}")
    apply_damage(input_path, output_path)
    typer.echo(f"파일 손상 완료. 결과: {output_path.name}")

@app.command(help="저음질 오디오를 딥러닝 모델로 복원합니다.")
def restore(
    input_path: Annotated[Path, typer.Option(
        help="저음질 .wav 파일 경로",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True
    )],
    output_path: Annotated[Path, typer.Option(
        help="저장할 복원된 .wav 파일 경로"
    )],
    model_path: Annotated[Path, typer.Option(
        help="사용할 .pth 모델 가중치 파일 경로",
        exists=True,
        file_okay=True,
        readable=True
    )]
):
    """
    저음질 오디오를 딥러닝 모델로 복원합니다.
    """
    typer.echo(f"파일 복원 시작: {input_path.name}")
    apply_restore(input_path, output_path, model_path)
    typer.echo(f"파일 복원 완료. 결과: {output_path.name}")

if __name__ == "__main__":
    app()
