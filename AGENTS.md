# 자동차 추천 실험

## 작업 시작

[PROJECT_BRIEF.md](PROJECT_BRIEF.md)에서 현재 상태와 미완료 범위를 확인한다. 벤치마크 32개 완료와 팀 과제 전체 완료를 구분한다. 보고서 작성이나 현황 확인을 위해 완료된 캠페인을 재개하거나 GPU를 할당하지 않는다.

- 결과 해석은 [최종 결과](docs/RESULTS_FINAL.md), 차종별 근거는 [실험 색인](docs/EXPERIMENT_INDEX.md), 역할은 [인수인계](docs/HANDOFF.md)를 확인한다.
- [원문](docs/sources/README.md)과 [회의 기록](docs/MEETING_NOTES.md)은 근거 자료로만 사용한다. 원문을 보존하고 제안, 결정, 관측 결과를 구분한다.
- 새 결과가 나오면 PROJECT_BRIEF와 README에 근거와 확인 시각을 반영하고 과거 기록은 보존한다. 작업은 이 저장소에서만 진행하고 SecondBrain에는 쓰지 않는다.

## 실행과 검증

- 실험 코드 변경, 데이터 처리, 결과 해석, Colab 또는 제어기 작업 전 [실험 운영 문서](docs/EXPERIMENT_OPERATIONS.md)의 해당 절을 읽는다. 원격 런타임은 `colab-operator`와 `scripts/colab.sh`를 사용한다.
- 로컬은 편집, 제어, 전송과 작은 수식 테스트로 제한한다. 전체 학습과 장기 평가는 Colab CUDA에서만 수행한다. CPU/MPS 대체 실행을 금지한다.
- 할당 전 세션, 비용, 제어기 소유권을 확인한다. 작업 VM은 기본 한 대다. 타인의 세션을 보존하고 체크포인트와 로그를 외부에 회수한 뒤 작업 VM 종료를 검증한다. 인증 정보는 출력하거나 커밋하지 않는다.
- 제공된 시간 분할을 유지한다. 인기군과 사용자 특성은 train으로만 계산하고 모델 선택은 valid로 한다. test를 튜닝에 쓰지 않는다. 평가 기준과 재현성 검사는 [결과 계약](docs/EXPERIMENT_OUTPUTS.md)을 따른다.
