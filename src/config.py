"""
애플리케이션 설정 관리
"""

import os
from pathlib import Path
from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field
from dotenv import load_dotenv

# 프로젝트 루트 디렉토리
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.env"

# .env 파일 로드
if CONFIG_FILE.exists():
    load_dotenv(CONFIG_FILE)

# 여러 API 키 로드 함수
def load_multiple_api_keys() -> List[str]:
    """환경변수에서 여러 API 키 로드"""
    keys = []
    
    # OPENAI_API_KEY_1, OPENAI_API_KEY_2, ... 형태로 찾기
    i = 1
    while True:
        key = os.getenv(f"OPENAI_API_KEY_{i}")
        if key:
            keys.append(key)
            i += 1
        else:
            break
    
    # 기본 키도 포함
    default_key = os.getenv("OPENAI_API_KEY")
    if default_key and default_key not in keys:
        keys.insert(0, default_key)
    
    return keys


class Settings(BaseSettings):
    """애플리케이션 설정"""
    
    # OpenAI API 설정
    openai_api_key: str = Field(
        default=os.getenv("OPENAI_API_KEY", ""),
        description="OpenAI API 키"
    )
    openai_api_keys: List[str] = Field(
        default_factory=load_multiple_api_keys,
        description="여러 개의 OpenAI API 키 목록"
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="사용할 OpenAI 모델"
    )
    openai_temperature: float = Field(
        default=0.1,
        description="LLM 온도 (0.0-1.0)"
    )
    openai_max_tokens: int = Field(
        default=4000,
        description="최대 토큰 수"
    )
    
    # 파일 경로 설정
    output_dir: Path = Field(
        default=PROJECT_ROOT / "output",
        description="출력 디렉토리"
    )
    input_dir: Path = Field(
        default=PROJECT_ROOT.parent / "references",
        description="입력 파일 디렉토리"
    )
    
    # 로깅 설정
    log_level: str = Field(
        default="INFO",
        description="로그 레벨"
    )
    log_file: Optional[Path] = Field(
        default=None,
        description="로그 파일 경로"
    )
    
    # 처리 설정
    batch_size: int = Field(
        default=10,
        description="배치 처리 크기"
    )
    parallel_agents: bool = Field(
        default=True,
        description="Agent 병렬 처리 여부"
    )
    
    # CTCAE Grading 규칙 파일
    ctcae_rules_file: Path = Field(
        default=PROJECT_ROOT.parent / "initial" / "rule_for_ctcae_grading.mdc",
        description="CTCAE grading 규칙 파일"
    )
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    def ensure_directories(self):
        """필요한 디렉토리 생성"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)


# 싱글톤 설정 인스턴스
settings = Settings()
settings.ensure_directories()


# 약물 분류 매핑
DRUG_CLASSIFICATION = {
    "페니라민": [
        "페니라민", "pheniramine", "chlorpheniramine", 
        "클로르페니라민", "peniramin"
    ],
    "경구용_스테로이드": [
        "소론도", "solondo", "프레드니솔론", "prednisolone",
        "프레드니손", "prednisone", "메틸프레드니솔론정",
        "methylprednisolone tab", "pd", "메드롤"
    ],
    "주사용_스테로이드": [
        "덱사메타손", "dexamethasone", "메틸프레드니솔론주",
        "methylprednisolone inj", "메틸피디", "methylpd",
        "하이드로코티손", "hydrocortisone", "솔루메드롤",
        "solumedrol"
    ],
    "에피네프린": [
        "에피네프린", "epinephrine", "아드레날린", "adrenaline",
        "에피펜", "epipen"
    ]
}


# 시스템별 증상 키워드
SYSTEM_SYMPTOMS = {
    "피부": [
        "발진", "rash", "두드러기", "urticaria", "가려움", "pruritus",
        "부종", "edema", "홍반", "erythema", "피부병변", "skin lesion",
        "수포", "blister", "발적", "redness", "피부변색", "discoloration",
        "손발증후군", "hand-foot syndrome", "탈모", "alopecia",
        "피부괴사", "skin necrosis", "스티븐스존슨", "stevens-johnson",
        "독성표피괴사", "toxic epidermal necrolysis", "ten",
        "전신 두드러기", "혈관 부종", "angioedema", "안검부종"
    ],
    "호흡기계": [
        "호흡곤란", "dyspnea", "기침", "cough", "천명", "wheezing",
        "천식", "asthma", "기관지경련", "bronchospasm", "호흡부전",
        "respiratory failure", "폐렴", "pneumonia", "폐부종",
        "pulmonary edema", "저산소증", "hypoxia", "빈호흡",
        "tachypnea", "무호흡", "apnea", "흉막삼출", "pleural effusion",
        "천식증상", "lyaryngeal edema"
    ],
    "소화기계": [
        "구역", "nausea", "구토", "vomiting", "설사", "diarrhea",
        "복통", "abdominal pain", "변비", "constipation", "소화불량",
        "dyspepsia", "복부팽만", "bloating", "위염", "gastritis",
        "구강점막염", "stomatitis", "식욕부진", "anorexia",
        "위장관출혈", "gi bleeding", "장염", "enteritis",
        "매스껍고", "복통있어", "토함"
    ],
    "심혈관계": [
        "빈맥", "tachycardia", "서맥", "bradycardia", "부정맥",
        "arrhythmia", "심계항진", "palpitation", "저혈압", "hypotension",
        "고혈압", "hypertension", "심부전", "heart failure",
        "심근경색", "myocardial infarction", "협심증", "angina",
        "실신", "syncope", "현기증", "dizziness", "qt연장", "qt prolongation"
    ],
    "신경계": [
        "두통", "headache", "어지럼증", "vertigo", "경련", "seizure",
        "의식소실", "loss of consciousness", "혼돈", "confusion",
        "졸림", "drowsiness", "불면", "insomnia", "떨림", "tremor",
        "마비", "paralysis", "감각이상", "paresthesia", "신경병증",
        "neuropathy", "뇌병증", "encephalopathy", "환각", "hallucination",
        "의식 잃고", "쓰러짐"
    ],
    "아나필락시스": [
        "아나필락시스", "anaphylaxis", "anaphylactic reaction",
        "anaphylactic shock", "아나필락틱 쇼크", "아나필락시스 반응",
        "아나필락시양반응", "anaphylactoid reaction", "anaphylactoid",
        "전신성 알레르기", "systemic allergic reaction",
        "전신성 과민반응", "systemic hypersensitivity",
        "다장기 침범", "multi-organ involvement",
        "급성 과민반응", "immediate hypersensitivity",
        "즉시형 과민반응", "생명위협반응", "life-threatening allergic reaction",
        "중증 알레르기 반응", "severe allergic reaction"
    ]
}


# 인과성 평가 매핑
CAUSALITY_MAPPING = {
    "certain": "확실함",
    "probable-likely": "가능성 높음",
    "probably-likely": "가능성 높음",
    "possible": "가능성 있음",
    "unlikely": "가능성 낮음",
    "conditional": "조건부",
    "unassessable": "평가 불가",
    "unclassified": "미분류"
}
