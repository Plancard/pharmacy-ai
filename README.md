# 약손 — 약국 조제 보조 서비스

처방전 사진을 올리면 조제지시서와 트레이 조제 계획을 만들고, 약사가 조제한 트레이 사진에서 알약을 찾아 계획대로 담겼는지 칸마다 검수하는 웹 서비스입니다. 판단이 필요한 곳에서는 흐름을 멈추고 약사의 확인을 받습니다.

```
처방전 사진 → 조제지시서·조제 계획 → 약사 승인 → 트레이 사진 → 칸별 검수 → (불일치 시 약사 확인) → 조제 이력
```

<p>
  <img src="web/static/img/landing/feat_rx.jpg" alt="처방전 인식 결과" width="540">
  <img src="web/static/img/landing/tray_after.jpg" alt="트레이 검수 결과" width="300">
</p>

## 주요 기능

| 기능 | 설명 |
|---|---|
| 처방전 인식 | 사진 속 처방전을 펴서 글자를 읽고, 약품·1회량·복용 시점·일수를 정리합니다. 품목기준코드와 약품명으로 약을 확정하고, 인식 신뢰도가 낮은 줄은 노란색으로 표시합니다 |
| 처방약 위험 대조 | 식약처 DUR 정보로 병용금기·성분 중복·효능군 중복을 찾아 위험·경고·주의로 나누고, 복약 문서에서 찾은 근거를 함께 보여 줍니다 |
| 조제지시서 승인 | 약사가 조제지시서와 칸 배치를 보고 승인하거나 항목을 고칩니다. 고친 항목만 다시 검사하며, 위험 항목은 수정하거나 사유를 적어야 진행됩니다 |
| 트레이 검수 | 4행(아침·점심·저녁·취침 전) × 3열(1~3일) 트레이 사진에서 알약을 찾아 칸마다 일치·불일치·확인 필요로 판정합니다. 모두 일치하면 바로 완료되고, 아니면 약사가 확인 완료나 재조제를 고릅니다 |
| 조제 이력 | 완료한 처방의 조제지시서·검수 결과·승인 기록을 기간·위험 단계·검수 결과로 찾아봅니다 |

대상 약품은 8종입니다: 타이레놀정500mg, 게보린정, 트리스펜연질캡슐, 프론크논캡슐, 아르펜정, 요비신정, 트립라인정, 뮤코다인캡슐200mg.

## 기술 스택과 구조

| 영역 | 사용 기술 |
|---|---|
| 웹 | Flask, Gunicorn, PostgreSQL 16 (psycopg 3) |
| Agent | LangGraph(체크포인트는 PostgreSQL), MCP, gpt-5-mini, 식약처 의약품·DUR API, RAG(BM25 + 임베딩) |
| CV | EasyOCR(처방전), YOLO26n(알약 검출), YOLO26n-seg(트레이 영역), OpenCV |
| 실행 | Docker Compose (web · db) |

```
web/       화면·API·DB (schema.sql), Agent와의 연결부
agent/     LangGraph 처방 흐름: 구조화 → 약품 매칭 → 위험 대조 → 조제 계획 → 승인 / 트레이 검수
cv/        처방전 OCR, 트레이 보정·알약 검출·칸 판정, 학습 데이터 준비 스크립트
tests/     pytest (web · agent · cv)
scripts/   확인·측정용 스크립트
```

## 실행 방법

Docker Desktop(또는 Docker Engine + Compose)이 필요합니다.

**1. 환경 변수**

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

`.env`에서 아래 값을 채웁니다.

| 항목 | 값 |
|---|---|
| `FLASK_SECRET_KEY` | 위 명령의 출력 |
| `POSTGRES_PASSWORD` | 영문·숫자로 정한 비밀번호. `DATABASE_URL`의 `CHANGE_ME`도 같은 값으로 |
| `OPENAI_API_KEY` | OpenAI API 키 |
| `DRUG_API_KEY` | 공공데이터포털 일반 인증키(Decoding) — 의약품 제품 허가정보·DUR 품목정보 |
| `AGENT_BACKEND` | `langgraph` |
| `CV_USE_STUB` | `0` |

API 키 없이 화면 흐름만 보려면 `AGENT_BACKEND=fake`, `CV_USE_STUB=1`(기본값)로 둡니다. 이때 결과는 정해진 예시 데이터로 나옵니다.

**2. 모델 가중치**

`.pt` 파일은 저장소에 없습니다. 받은 가중치를 아래 경로에 둡니다.

```
models/v2b/weights/last.pt      알약 검출
models/seg_v1/weights/best.pt   트레이 영역 분할
```

**3. 실행**

```bash
mkdir -p var
docker compose up --build -d
docker compose ps        # db · web이 healthy가 되면 준비 완료
```

http://localhost:5000 에 접속해 기본 계정 **ph1 / 12345678**로 로그인합니다. 기본 계정은 DB에 계정이 하나도 없을 때 자동으로 만들어집니다. 처음 빌드는 PyTorch·EasyOCR 모델을 내려받느라 몇 분 걸립니다.

같은 네트워크의 다른 PC에서 접속하려면 `.env`에 `WEB_BIND=0.0.0.0`을 넣고 다시 띄운 뒤 `http://<이 PC의 IP>:5000`으로 접속합니다.

```bash
docker compose down        # 종료 (DB 데이터는 남음)
docker compose down -v     # DB까지 삭제
```
