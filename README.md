# RB-Y1 SmolVLA: 현재 EE 관측·EE 행동·FP32-master

기본 실습 환경에서 학습·평가한 최신 실험의 공유본입니다. 최종 모델 1개,
변경 코드, 학습 설정, 수치 데이터와 메타정보, 학습 카메라 영상, 평가 결과를 포함합니다.
학습 영상은 원본 500개 시연의 카메라 3대 영상으로, MP4 20개·약 3.92GB입니다.
중간 체크포인트와 optimizer 상태는 포함하지 않습니다.

## 내려받기

모델 가중치와 학습 영상은 Git LFS로 저장합니다. Git LFS를 설치한 뒤 내려받으세요.
이미 저장소를 받았다면 해당 폴더에서 `git pull`과 `git lfs pull`을 실행하면 됩니다.

```bash
git lfs install
git clone https://github.com/kwongeunwoo/Robotics_Simulation_Assignment3_data.git
cd Robotics_Simulation_Assignment3_data
git lfs pull
```

## 변경한 내용

- 관측 34차원: 오른팔 관절 7 + 왼팔 관절 7 + 오른손·왼손 그리퍼 상태 2 + 현재 양손 EE 자세 18.
- EE 자세는 오른손 → 왼손 순서입니다. 한 손은 위치 xyz 3개와 회전행렬의 첫 두 열 6개로 표현합니다.
- 위치와 회전은 로봇 base 좌표계 기준입니다. TCP는 원래 기구학 코드의 손가락 중앙 프레임이며, EE 링크에서 로컬 z 방향으로 −0.1045m 떨어져 있습니다.
- EE 관측은 실제 관절값의 FK로 계산합니다. 목표 상대위치·회전, 물체 추적기, 오라클의 미래 subgoal은 관측에 사용하지 않습니다.
- 행동 20차원: 오른손 EE 9 + 왼손 EE 9 + 오른손·왼손 그리퍼 명령 2. 오라클의 관절 목표에 FK를 적용해 학습 정답으로 변환했습니다.
- 실행은 EE 목표에 LPF(alpha=0.45)를 적용한 뒤 원래 IK로 관절 목표를 계산합니다. 그리퍼 명령은 필터링하지 않습니다.
- 학습은 FP32-master 가중치와 AdamW 상태를 사용합니다. 동결된 VLM의 연산 정밀도는 유지합니다. 메모리 절약을 위한 activation checkpointing을 적용했습니다.

오라클 성공 시연 500개(과업별 50개, 수집 seed 0~49), 학습 seed 1000,
25,000스텝, batch 16, 마지막 25,000스텝 모델을 사용했습니다.
관측 구성과 학습 정밀도가 함께 바뀌었으므로 EE40 대비 차이를 FP32만의 효과로 해석할 수 없습니다.

## 실행 환경

실습 가이드의 `lerobot-arena`, `lightwheel_rby1_transfer`, `rby1-sim-isaac`,
IsaacLab, Lightwheel asset과 Hugging Face 모델 캐시가 필요합니다.
프로젝트 기준 커밋과 Python 패키지 버전은 `configs/environment.json`에 기록했습니다.
`code/`에는 현재 실행에 필요한 공통 모듈도 포함되어 있습니다. 공통 모듈에 남은
다른 관측 차원용 분기는 이번 34차원 모델에서 사용하지 않습니다.

```bash
conda activate lerobot-arena
cd /path/to/RBY1_SmolVLA_팀원공유
export RBY1_TRANSFER_ROOT="$HOME/lightwheel_rby1_transfer"
bash run.sh check
```

`check`는 CPU에서 FK·회전 변환, 관측 구성, 학습 optimizer 저장·복원,
데이터 차원과 모델·정규화 파일을 확인합니다. 평가 성공률을 새로 측정하지는 않습니다.

## 모델 평가

학습 카메라 영상 없이 평가할 수 있습니다. 첫 명령은 실행 확인용 1회,
두 번째는 T7 50회, 세 번째는 모든 과업의 50회 평가입니다.

```bash
bash run.sh eval T7 1
bash run.sh eval T7
bash run.sh eval-all
```

새 결과는 `runs/evaluation/`에 저장됩니다. 보관된 원래 결과는 `results/`입니다.
평가 seed는 100000~100049, 15fps, n_action_steps=50을 사용합니다.
장면·로봇·카메라·성공 판정과 과업별 최대 step은 기본 실습 설정을 사용합니다.
처음 1회를 실행한 뒤 전체 평가를 하면 같은 출력 폴더에서 남은 평가를 이어갑니다.

## 같은 조건으로 재학습

`data/dataset/videos`에 수치 데이터와 정확히 대응하는 원본 학습 영상이 포함되어 있습니다.
아래 명령은 포함된 영상을 사용합니다. 다른 위치에 같은 영상을 보관했다면
두 번째 인자로 해당 `videos` 폴더를 지정할 수도 있습니다.

```bash
bash run.sh prepare
bash run.sh train
```

원본 영상의 파일 경로와 크기를 대조한 후, 외부 영상을 지정한 경우에만 링크를 만듭니다. 로컬 HF 캐시의
`lerobot/smolvla_base`에서 34차원 입력 초기 모델을 재생성합니다. 최초 16개 입력의
가중치를 유지하고 새 EE 입력 가중치는 0으로 초기화합니다. 재학습 모델은
`runs/training/`에 저장하며, 공유된 최종 모델을 덮어쓰지 않습니다.

데이터 변환에 사용한 함수는 `code/RBY1_SmolVLA_상대위치/object_tracking/`의
`prepare_ee_actions.py`, `prepare_ee_state.py`에 있습니다. 재학습은 제공된 최종 변환
데이터를 사용하므로 이전 22·40차원 데이터나 추적기 모델이 필요하지 않습니다.

## 결과와 파일 확인

- `results/comparison.csv`, `results/comparison.json`: 과업별·전체 비교. EE22의 미완료 평가는 별도 표시합니다.
- `results/current/`: 최신 모델의 평가 500회, 실패 단계 분석, 수치 궤적과 대표 성공·실패 영상.
- `results/references/`: 기본·기본+LPF·EE22·EE40의 평가 요약과 성공·실패 기록. 비교 모델 가중치는 포함하지 않습니다.
- `results/resources.json`: 학습 소요 시간과 nvidia-smi로 기록한 최대 VRAM.
- `SHA256SUMS`: 공유 파일 무결성 확인. `sha256sum -c SHA256SUMS`로 확인할 수 있습니다.

평균 ± 표준편차는 과업 10개의 성공률에 대한 값이며, 학습 seed 반복 실험의 표준편차가 아닙니다.
