# AI Model Study

옷 얼룩 탐지 서비스(Stainless / MicroLens)를 만들면서 YOLO 계열 모델을 학습·개선한 과정을 기록한 저장소입니다.
YOLOv5 온디바이스 방식에서 출발해, YOLOv8 베이스라인 실험을 거쳐 YOLOv12 서버 기반 구조로 전환한 과정을 담고 있습니다.

## 저장소 구성

```
ai-model-study/
├── yolov5/          # 1단계: YOLOv5s + Android(tflite) 온디바이스
│   ├── 모델학습*.md         # 데이터셋 구축·학습·디버깅 기록
│   ├── stainless.ipynb      # Colab 학습/변환/추론 노트북
│   └── YOLOv5_데이터셋설계.docx
└── yolov12/         # 2단계: YOLOv8 베이스라인 → YOLOv12m 서버 추론
    ├── yolov12.md           # 모델 선정 근거·아키텍처 비교·학습 설정 정리
    ├── micro-lens-train.ipynb  # YOLOv12m 학습/ONNX 변환/추론 노트북
    ├── dirty_teeth_detection_v1/   # 학습 결과 (지표 곡선, 혼동행렬, 예측 샘플)
    └── stain_classification_v1/    # 학습 결과 (지표 곡선, 혼동행렬, 예측 샘플)
```

> 학습된 가중치(`best.pt`, `best.onnx` 등)는 용량 문제(파일당 50~100MB)로 저장소에서 제외했습니다.

## 1단계 — YOLOv5 온디바이스 (2023)

캡스톤 프로젝트에서 스마트폰 카메라로 실시간 얼룩을 탐지하는 것이 목표였습니다.

**데이터셋 직접 구축** ([상세 기록](yolov5/모델학습%203aeec63d769480329dd5c0144e4f3593.md))
- 이미지 크롤러(AutoCrawler)로 705장 수집 + 직접 촬영 220여 장
- 촬영 시나리오를 설계해 수집: 옷 종류(규칙/불규칙 무늬, 로고·단추·지퍼), 얼룩 형태(선·점·원·불규칙·자국), 얼룩 색, 장애물(손·바닥·물체)
- Roboflow로 라벨링·전처리·증강

**모델 선정과 학습**
- 온디바이스 실시간 추론이 전제라 가장 가볍고 FPS가 높은 `yolov5s` 선택
- `img 640 / batch 16 / epochs 70~100`으로 Colab에서 학습 후 tflite로 변환해 Android 앱에 탑재

**성능 개선 시도**
- Background image 추가로 False Positive 감소 (ultralytics 공식 가이드 참고)
- "모든 얼룩"이 아니라 생활 속 빈도가 높은 얼룩으로 클래스 재설계: 커피·음료 / 김치·음식 / 볼펜 3클래스
- 라벨링 기준 재정립(세세한 점 무시), 데이터 증강 조정

**디버깅 기록**
- 음료 클래스만 출력되는 문제: 최고 신뢰도 클래스 1개만 반환하던 Android 추론 코드를 임계값 이상 전체 클래스 반환으로 수정. 실제 원인 중 하나는 tflite 파일이 여러 개 존재했던 것 — IDE가 가리키는 에러 위치가 진짜 원인이 아닐 수 있다는 교훈
- 카메라 프리뷰 후 촬영이 안 되던 문제: 레이아웃 변수 오수정, backgroundHandler 중복 생성이 원인

## 2단계 — YOLOv8 베이스라인 실험

서버 기반 전환을 검토하면서 YOLOv8m으로 베이스라인을 잡았습니다. 각 폴더의 `args.yaml`, `results.csv`와 지표 곡선·혼동행렬·검증 배치 예측 이미지가 그대로 남아 있습니다.

| 실험 | 모델 | Epochs | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| [dirty_teeth_detection_v1](yolov12/dirty_teeth_detection_v1/) | YOLOv8m | 50 | 1.000 | 0.828 | 0.887 | 0.616 |
| [stain_classification_v1](yolov12/stain_classification_v1/) | YOLOv8m | 70 (best@55) | 0.898 | 0.847 | 0.910 | 0.609 |

*지표는 results.csv 기준 mAP50 최고 epoch의 값입니다.*

## 3단계 — YOLOv12 전환 (2026)

[yolov12/yolov12.md](yolov12/yolov12.md)에 선정 근거와 학습 설정을 정리했습니다.

**왜 YOLOv12인가**
- 얼룩은 경계가 흐릿하고 형태가 비정형이라, 국소 특징 중심의 CNN보다 이미지 전체 맥락을 보는 attention 기반 구조가 "옷 무늬 vs 오염" 구분에 유리하다고 판단
- Anomaly Detection 방식(1안)은 체크·꽃무늬·로고 같은 실생활 의류 패턴을 얼룩으로 오인할 위험이 커서 Supervised Detection(2안) 채택

**온디바이스 → 서버 전환 근거**
- 시각장애인 사용자에게는 속도보다 "미세한 얼룩을 놓치지 않는 신뢰성"이 우선 — FP32/고해상도/attention을 온전히 쓸 수 있는 서버 추론 선택
- 사용자 시나리오도 실시간 음성 안내(반복 소음)에서 사진 여러 장 업로드 후 일괄 분석으로 변경
- 서버 로그로 실제 사용자 얼룩 사진을 수집해 데이터 부족(1,000장)을 보완하는 선순환 구조

**데이터셋**
- 옷 얼룩 1,000장 → Roboflow 증강 후 3,000장 (train 86% / valid 10% / test 5%)
- 증강: Grayscale 10%, Hue ±32°, Brightness ±25%, Blur 2.5px

**학습 설정** ([micro-lens-train.ipynb](yolov12/micro-lens-train.ipynb))
```python
model = YOLO('yolo12m.pt')
model.train(epochs=150, imgsz=640, batch=32, patience=50,
            optimizer='AdamW', lr0=0.001, cos_lr=True, amp=True,
            mosaic=1.0, hsv_s=0.5, hsv_v=0.3)
```

**배포 파이프라인**
- `best.pt` → ONNX 변환(`opset=17, dynamic=True`) → FastAPI 서버에서 PyTorch 의존성 없이 추론
- `dynamic=True`로 사용자 촬영 사진의 다양한 해상도·비율 대응

## 배운 것

- 데이터셋 설계가 모델보다 먼저다: 촬영 시나리오(무늬·얼룩 형태·장애물)를 정의하고 수집해야 실생활 성능이 나온다
- 타깃을 좁히면 성능이 오른다: 모든 얼룩이 아니라 생활 빈도 높은 3종에 집중
- 배포 환경이 모델 선택을 결정한다: 온디바이스(경량·양자화) vs 서버(정밀도·고해상도)의 트레이드오프를 서비스 가치(신뢰성) 기준으로 판단
- val loss 추이와 `val_batch*_labels vs pred` 비교로 과적합 여부와 놓치는 얼룩 유형을 판단하고 다음 실험 방향을 정한다
