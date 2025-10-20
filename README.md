# 약물 부작용(ADE) 및 유발검사(Challenge Test) 추출 시스템

HL7 FHIR `AllergyIntolerance` 리소스의 비정형 텍스트에서 약물 부작용(ADE) 및 약물 유발검사(Challenge Test) 정보를 자동으로 추출하고 분석하는 시스템입니다. Streamlit 기반의 사용자 친화적인 UI를 통해 손쉽게 데이터를 처리하고 결과를 확인할 수 있습니다.

![Streamlit UI Screenshot](https://user-images.githubusercontent.com/12345/screenshot.png) <!--- 실제 이미지 경로로 교체 필요 --->

## ✨ 주요 기능

- **🖥️ 직관적인 Streamlit UI**: 파일 업로드, 모델 선택, API 키 입력, 결과 확인 및 다운로드까지 모든 과정을 웹 인터페이스에서 손쉽게 수행할 수 있습니다.
- **🤖 다중 Agent를 통한 정교한 분석**:
  - **Agent1 (LLM)**: `gpt-4o-mini`, `gpt-5` 등 최신 언어 모델을 활용하여 비정형 텍스트에서 ADE와 유발검사 정보를 맥락적으로 추출합니다.
  - **Agent1 (Simple)**: API 키 없이 사용 가능한 규칙 기반 모델로, 명확한 패턴의 정보를 빠르게 추출합니다.
  - **Agent2 (Coded)**: FHIR 리소스의 구조화된 필드에서 직접 정보를 추출합니다.
- **🔬 유발검사(Challenge Test) 자동 추출**: 텍스트에 기술된 피부반응검사(SPT, IDT), 경구/정맥 유발검사 등의 프로토콜과 결과를 구조화하여 추출합니다.
- **🩺 상세한 증상 분석 및 CTCAE 등급 평가**:
  - **6개 시스템 분류**: 피부, 호흡기, 소화기, 심혈관, 신경계, 그리고 **아나필락시스**를 포함한 시스템별로 증상을 자동 분류합니다.
  - **CTCAE Grading**: 각 증상에 대해 [CTCAE(Common Terminology Criteria for Adverse Events)](https://ctep.cancer.gov/protocoldevelopment/electronic_applications/ctc.htm) 기준에 따라 심각도 등급을 자동으로 평가합니다.
- **⚙️ 유연한 처리 옵션**:
  - **모델 선택**: 필요에 따라 다양한 OpenAI 모델을 선택하여 사용할 수 있습니다.
  - **다중 API 키 지원**: 여러 개의 OpenAI API 키를 등록하여 요청을 분산하고, 속도 제한(rate limit) 문제를 완화할 수 있습니다.
  - **병렬 처리**: 다중 코어 CPU를 활용하여 대량의 데이터를 빠르게 처리합니다.
- **📊 다양한 출력 형식**: 추출된 데이터는 **JSON**과 **Excel** 형식으로 내보낼 수 있어 추가 분석 및 활용이 용이합니다.

## 🚀 시작하기

### 1. 가상환경 활성화

프로젝트 루트 디렉토리에서 다음 명령을 실행하여 Python 가상환경을 활성화합니다.

```bash
source ade_venv/bin/activate
```

### 2. API 키 설정

`ade_processor/config.env` 파일을 열고 OpenAI API 키를 설정합니다. 여러 개의 키를 등록하여 병렬 처리 시 요청을 분산할 수 있습니다.

```dotenv
# 주 API 키 (필수)
OPENAI_API_KEY="sk-..."

# 보조 API 키 (선택 사항, 병렬 처리 시 사용)
# OPENAI_API_KEY_1="sk-..."
# OPENAI_API_KEY_2="sk-..."
```

### 3. Streamlit 앱 실행

다음 명령을 실행하여 Streamlit 애플리케이션을 시작합니다.

```bash
cd ade_processor
streamlit run streamlit_app.py
```

실행 후 브라우저에서 자동으로 UI가 열립니다. 화면의 안내에 따라 FHIR JSON 파일을 업로드하고 분석을 시작하세요.

## 📁 프로젝트 구조

- `ade_processor/src/`: 메인 소스 코드
  - `main.py`: 데이터 처리 파이프라인을 관장하는 메인 컨트롤러
  - `agents/`: 데이터 추출 로직을 담고 있는 Agent들
    - `agent1_llm.py`: LLM 기반 정보 추출
    - `agent1_simple.py`: 규칙 기반 정보 추출
    - `agent2_coded.py`: FHIR 필드 기반 정보 추출
  - `processors/`: 데이터 전처리 및 후처리 모듈 (FHIR 로더, CTCAE Grader 등)
  - `models.py`: 데이터 구조를 정의하는 Pydantic 모델
- `ade_processor/streamlit_app.py`: Streamlit UI 코드
- `ade_processor/output/`: 결과 파일이 저장되는 디렉토리
- `references/`: FHIR 샘플 데이터 등 참조 파일

## 📚 고급 사용법: 명령줄 인터페이스(CLI)

UI 없이 터미널에서 직접 데이터를 처리할 수도 있습니다.

```bash
cd ade_processor

# 기본 실행 (FHIR 샘플 파일, 병렬 처리)
python -m src.main ../references/충북대_FHIR_sample_20240523.json --parallel

# 특정 Agent만 선택하여 실행
python -m src.main <file_path> --agents agent1 agent2

# 출력 형식 지정 (json, excel)
python -m src.main <file_path> --output-format json
```

## 🛠️ 문제 해결

- **API 키 오류**: `config.env` 파일에 유효한 OpenAI API 키가 올바르게 입력되었는지 확인하세요.
- **모듈 Import 오류**: 가상환경이 정상적으로 활성화되었는지 확인하세요. (`source ade_venv/bin/activate`)
- **Streamlit 앱 실행 오류**: `streamlit run streamlit_app.py` 명령을 `ade_processor` 디렉토리 내에서 실행했는지 확인하세요.

## 👨‍💻 개발 정보

- **언어**: Python 3.13
- **주요 라이브러리**: Streamlit, Pydantic, OpenAI, Pandas, Loguru
- **FHIR 표준**: R4
