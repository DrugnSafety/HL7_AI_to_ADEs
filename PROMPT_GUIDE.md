# LLM 프롬프트 가이드 (Agent1)

이 문서는 `agent1_llm.py`에서 사용하는 OpenAI LLM 프롬프트의 구조와 목적을 설명합니다. 프롬프트는 **ADE(약물 부작용) 추출**과 **Challenge Test(유발검사) 추출**의 두 가지 주요 작업을 위해 설계되었습니다.

## 1. ADE (Adverse Drug Event) 추출 프롬프트

이 프롬프트는 FHIR `AllergyIntolerance` 리소스의 비정형 텍스트에서 단일 약물 부작용 이벤트와 관련된 상세 정보를 추출하는 데 사용됩니다.

### 목적
- 특정 날짜 또는 사건과 관련된 상세 설명, 원인 약물, 증상, 인과성 등을 정확하게 식별하고 구조화합니다.
- 복잡한 텍스트 내용 속에서 여러 이벤트가 혼재할 때, 명확하게 하나의 이벤트에만 집중하도록 유도합니다.

### 프롬프트 구조

```
## 약물 부작용 이벤트 추출

[CONTEXT]
{full_description}

[FOCUS]
{event_text}

[INSTRUCTIONS]
1.  Read the entire [CONTEXT].
2.  Locate the specific event described in the [FOCUS] snippet.
3.  Extract the following information for that event ONLY. Do not include information from other events.
4.  `description_detailed`: Use the exact text provided in the [FOCUS] block as the value for this field. Copy it directly without any modification or summarization.
5.  `culprit_drug`: Identify the single drug that caused this event. The drug name must be a plausible medication name. **Crucially, DO NOT extract** words like "OK", "None", "촬영", "경구약", "치과치료", "진통소염제", "퇴원약", "주사". If no specific drug name can be identified, return null.
6.  All other fields (`증상_발생일`, `증상`, `인과성평가`, etc.) must also correspond ONLY to this specific event.
7.  Provide your answer in a valid JSON format with the keys specified in the example below.

[JSON OUTPUT STRUCTURE]
{{
    "description_detailed": "[FOCUS] 블록의 텍스트를 그대로 복사",
    "culprit_drug": {{
        "drug_name": "...",
        "drug_code": "...",
        "drug_system": "..."
    }},
    "증상_발생일": "YYYY-MM-DD",
    "증상_발생시간_분": "약물 투여 후 증상 발생까지의 시간(분)",
    "증상": {{
        "피부": ["증상1", "증상2"],
        "호흡기계": ["증상1", "증상2"],
        "소화기계": ["증상1", "증상2"],
        "심혈관계": ["증상1", "증상2"],
        "신경계": ["증상1", "증상2"],
        "아나필락시스": ["증상1", "증상2"],
        "기타": ["증상1", "증상2"]
    }},
    "인과성평가": "확실함/가능성 높음/가능성 있음/가능성 낮음/평가 곤란/해당 없음",
    "약물치료": {{
        "약물치료여부": true/false,
        "치료약물": ["약물1", "약물2"],
        "응급실_방문여부": true/false
    }}
}}
```

### 주요 파라미터 설명
- **`{full_description}`**: [CONTEXT] 블록에 삽입되며, FHIR 리소스의 전체 `description` 텍스트를 제공합니다. LLM이 이벤트의 전체 맥락을 이해하는 데 사용됩니다.
- **`{event_text}`**: [FOCUS] 블록에 삽입되며, 날짜나 특정 키워드를 기준으로 분리된 개별 이벤트 텍스트 조각입니다. LLM이 추출 작업을 집중해야 할 대상을 명확히 지정합니다.

---

## 2. Challenge Test (유발검사) 추출 프롬프트

이 프롬프트는 텍스트에서 수행된 모든 약물 유발검사(피부반응검사, 경구/정맥 유발검사 등) 정보를 찾아 구조화된 형식으로 추출하는 데 사용됩니다.

### 목적
- 텍스트에 흩어져 있는 여러 유발검사 기록을 식별하고, 각각을 별개의 JSON 객체로 추출합니다.
- 검사일, 검사 약물, 검사 유형, 결과 등 핵심 정보를 정확하게 추출하도록 유도합니다.

### 프롬프트 구조

```
## 약물 확진검사 정보 추출

### 중요 안내
- 이 프롬프트는 **확진검사(Challenge Test)** 정보만 추출합니다
- 일반적인 부작용 이벤트는 별도로 처리되므로 여기서는 제외합니다
- SPT, IDT, 유발검사, 패치테스트 등 의도적인 알레르기 검사만 포함합니다

### 분석할 텍스트
{text}

### JSON 출력 형식
{{
    "challenge_tests": [
        {{
            "description_detailed": "이 검사 정보를 추출한 원본 텍스트 구절",
            "검사일": "YYYY-MM-DD",
            "검사장소": "병원명 또는 null",
            "검사약물": "약물명",
            "검사약물_ATC코드": "ATC 코드 또는 null",
            "검사프로토콜": {{
                "검사유형": "SPT/IDT/경구유발/정맥유발/패치테스트/기타",
                "검사방법": "구체적 프로토콜 설명",
                "투여용량": "용량 정보 또는 null"
            }},
            "검사결과": "양성/음성/equivocal",
            "결과_onset_분": 15,
            "결과_증상": "관찰된 증상 또는 null",
            "전처치": "사전 투약 약물 또는 null",
            "비고": "추가 정보 또는 null"
        }}
    ]
}}

### 작업 지침

#### 1. 검사 식별
- 텍스트 전체를 읽고, 수행된 모든 약물 유발검사(SPT, IDT, 경구/정맥 유발검사 등)를 찾아 각각 별개의 JSON 객체로 추출합니다.
- `description_detailed` 필드에는, 해당 검사 정보를 추출한 원본 텍스트 구절을 그대로 복사하여 넣습니다. 예: "'23.10.10 ceftriaxone SPT 이상반응+ , 이후 IDT equivocal"

#### 2. 주요 필드 추출
- **검사일, 검사약물, 검사결과**는 가장 중요한 정보이므로 반드시 추출해야 합니다.
- **검사유형**은 "SPT", "IDT", "경구유발", "정맥유발", "패치테스트", "기타" 중 하나로 분류합니다.

#### 3. 결과 분류
- **양성**: `양성`, `positive`, `+`, `이상반응+` 등
- **음성**: `음성`, `negative`, `-`, `이상반응-` 등
- **Equivocal**: `equivocal`, `애매`, `판정보류` 등

텍스트에서 확진검사 정보를 찾을 수 없으면 빈 배열을 반환합니다: {{"challenge_tests": []}}
```

### 주요 파라미터 설명
- **`{text}`**: 분석할 텍스트 블록에 삽입되며, `description` 텍스트에서 ADE 관련 부분을 제외한 유발검사 관련 텍스트만을 담고 있습니다.
