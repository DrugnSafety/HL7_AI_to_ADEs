# 💊 ADE & Challenge Test 추출 시스템 - Streamlit 사용 가이드

## 🚀 빠른 시작

### 1. 가상환경 활성화
```bash
# 가상환경이 이미 있는 경우
source ade_venv/bin/activate  # Mac/Linux
# 또는
ade_venv\Scripts\activate  # Windows

# 가상환경이 없는 경우 새로 생성
python -m venv ade_venv
source ade_venv/bin/activate
```

### 2. 의존성 설치
```bash
cd ade_processor
pip install -r requirements.txt
```

### 3. Streamlit 앱 실행
```bash
streamlit run streamlit_app.py
```

브라우저에서 자동으로 http://localhost:8501 이 열립니다.

## 📋 주요 기능

### 1. 두 가지 Agent 모드

#### 🤖 LLM Agent (고급)
- **장점**: 
  - GPT 기반 고도화된 프롬프트 사용
  - 높은 정확도의 ADE 추출
  - 복잡한 텍스트 이해 가능
- **단점**: 
  - OpenAI API 키 필요
  - 처리 시간이 더 오래 걸림
  - API 사용 비용 발생

#### ⚡ Simple Agent (기본)
- **장점**: 
  - API 키 불필요
  - 빠른 처리 속도
  - 무료 사용 가능
- **단점**: 
  - 규칙 기반 추출로 정확도가 낮을 수 있음
  - 복잡한 패턴 인식 제한

### 2. 추출 가능한 정보

#### 약물부작용 (ADE) 정보
- 원인 약물명 및 약물 계열
- 증상 발생일 및 시간
- 시스템별 증상 (피부, 호흡기, 순환기, 소화기, 신경계 등)
- CTCAE 등급 평가
- WHO-UMC 인과성 평가
- 치료 약물 및 응급실 방문 여부

#### Challenge Test 정보
- 검사 유형 (SPT, IDT, 경구/정맥 유발, 패치테스트)
- 검사 약물 및 ATC 코드
- 검사 결과 (양성/음성/equivocal)
- 전처치 약물
- 증상 발생 시간

## 📱 사용 방법

### Step 1: Agent 선택
1. 왼쪽 사이드바에서 Agent 타입 선택
   - LLM Agent 선택 시: OpenAI API 키 입력 필요
   - Simple Agent 선택 시: 바로 사용 가능

### Step 2: 파일 업로드
1. "파일 업로드" 탭 선택
2. FHIR Bundle JSON 파일 선택
3. "처리 시작" 버튼 클릭

### Step 3: 결과 확인
- **결과 분석 탭**: ADE 통계 및 상세 정보
- **Challenge Tests 탭**: 확진검사 결과
- **내보내기 탭**: JSON/Excel/CSV 형식으로 다운로드

## 🔧 고급 설정

### 환경 변수 설정 (.env 파일)
```bash
# OpenAI 설정
OPENAI_API_KEY=your-api-key-here
OPENAI_MODEL=gpt-4o
OPENAI_TEMPERATURE=0.1
OPENAI_MAX_TOKENS=4000

# 출력 설정
OUTPUT_DIR=output
LOG_LEVEL=INFO

# 처리 옵션
PARALLEL_AGENTS=true
BATCH_SIZE=10
```

### 커스텀 설정
`src/config.py` 파일에서 추가 설정 가능:
- 캐시 설정
- 재시도 설정
- 타임아웃 설정

## 📊 출력 형식

### JSON 형식
```json
{
  "meta_data": {...},
  "ADEs": [
    {
      "agent_name": "agent1",
      "culprit_drug": {...},
      "증상": {...},
      "증상_CTCAE_grade": "3",
      ...
    }
  ],
  "challenge_tests": [
    {
      "검사일": "2023-10-10",
      "검사약물": "ceftriaxone",
      "검사결과": "양성",
      ...
    }
  ]
}
```

### Excel 형식
- **ADE 시트**: 모든 ADE 정보
- **Challenge Tests 시트**: 모든 확진검사 정보

## 🐛 문제 해결

### Streamlit 실행 오류
```bash
# 포트 충돌 시 다른 포트 사용
streamlit run streamlit_app.py --server.port 8502
```

### 메모리 부족
```bash
# 메모리 제한 증가
export STREAMLIT_SERVER_MAX_UPLOAD_SIZE=200
streamlit run streamlit_app.py
```

### API 키 오류
- OpenAI API 키가 올바른지 확인
- API 키에 충분한 크레딧이 있는지 확인
- 네트워크 연결 확인

## 📝 주의사항

1. **데이터 보안**: 
   - 민감한 의료 데이터를 다룰 때는 주의
   - API 키를 코드에 직접 입력하지 마세요

2. **처리 시간**:
   - 대용량 파일은 처리 시간이 오래 걸릴 수 있습니다
   - LLM Agent는 Simple Agent보다 느립니다

3. **결과 검증**:
   - 자동 추출 결과는 반드시 의료 전문가가 검토해야 합니다
   - 특히 Simple Agent 결과는 추가 검증이 필요할 수 있습니다

## 💡 팁

1. **시작은 Simple Agent로**: 
   - 먼저 Simple Agent로 빠르게 결과를 확인
   - 필요시 LLM Agent로 정밀 분석

2. **배치 처리**: 
   - 여러 파일을 처리할 때는 병렬 처리 옵션 활용

3. **필터 활용**: 
   - Agent별, CTCAE Grade별 필터로 원하는 정보만 확인

4. **Export 기능**: 
   - Excel로 내보내서 추가 분석
   - CSV로 내보내서 다른 도구와 연동

## 📚 추가 문서

- [CTCAE Grading 기준](references/ctcae_grading_criteria_by_claude.md)
- [ADE 추출 프롬프트](references/adverse_event_extraction_prompt_by_claude.md)
- [Challenge Test 프롬프트](references/challenge_test_prompt_by_claude.md)

## 🆘 지원

문제가 발생하면:
1. 로그 파일 확인 (`output/logs/`)
2. `.env` 파일 설정 확인
3. Python 버전 확인 (3.8+ 권장)
