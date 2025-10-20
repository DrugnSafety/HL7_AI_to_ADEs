"""
FHIR AllergyIntolerance 데이터를 위한 Pydantic 모델 정의
"""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime, date
from enum import Enum


# ================== 기본 FHIR 모델 ==================

class Coding(BaseModel):
    """FHIR Coding 데이터 타입"""
    system: Optional[str] = Field(None, description="코드 시스템 URI")
    code: Optional[str] = Field(None, description="코드 값")
    display: Optional[str] = Field(None, description="코드 표시명")


class CodeableConcept(BaseModel):
    """FHIR CodeableConcept 데이터 타입"""
    coding: Optional[List[Coding]] = Field(None, description="코딩 목록")
    text: Optional[str] = Field(None, description="텍스트 표현")


class Reference(BaseModel):
    """FHIR Reference 데이터 타입"""
    reference: Optional[str] = Field(None, description="참조 URL")
    display: Optional[str] = Field(None, description="표시 텍스트")


class Identifier(BaseModel):
    """FHIR Identifier 데이터 타입"""
    system: Optional[str] = Field(None, description="식별자 시스템")
    value: Optional[str] = Field(None, description="식별자 값")


class Meta(BaseModel):
    """FHIR Meta 데이터"""
    versionId: Optional[str] = Field(None, description="버전 ID")
    lastUpdated: Optional[str] = Field(None, description="최종 업데이트 시각")
    source: Optional[str] = Field(None, description="소스")
    profile: Optional[List[str]] = Field(None, description="프로파일 URL 목록")


class Annotation(BaseModel):
    """FHIR Annotation 데이터 타입"""
    text: str = Field(..., description="주석 텍스트")


class Extension(BaseModel):
    """FHIR Extension 데이터 타입"""
    url: str = Field(..., description="확장 URL")
    extension: Optional[List[Dict[str, Any]]] = Field(None, description="중첩된 확장")
    valueCode: Optional[str] = Field(None, description="코드 값")
    valueCodeableConcept: Optional[CodeableConcept] = Field(None, description="코드 개념")
    valueString: Optional[str] = Field(None, description="문자열 값")


class AllergyIntoleranceReaction(BaseModel):
    """알레르기/불내성 반응"""
    substance: Optional[CodeableConcept] = Field(None, description="원인 물질")
    manifestation: Optional[List[CodeableConcept]] = Field(None, description="증상")
    description: Optional[str] = Field(None, description="반응 설명")
    onset: Optional[str] = Field(None, description="발생 시각")
    severity: Optional[str] = Field(None, description="중증도")
    extension: Optional[List[Extension]] = Field(None, description="반응 확장")


class AllergyIntolerance(BaseModel):
    """FHIR AllergyIntolerance 리소스"""
    resourceType: str = Field("AllergyIntolerance", description="리소스 타입")
    id: str = Field(..., description="리소스 ID")
    meta: Optional[Meta] = Field(None, description="메타데이터")
    identifier: Optional[List[Identifier]] = Field(None, description="식별자")
    clinicalStatus: Optional[CodeableConcept] = Field(None, description="임상 상태")
    category: Optional[List[str]] = Field(None, description="카테고리")
    criticality: Optional[str] = Field(None, description="심각도")
    patient: Optional[Reference] = Field(None, description="환자 참조")
    onsetDateTime: Optional[str] = Field(None, description="발생 일시")
    recordedDate: Optional[str] = Field(None, description="기록 일자")
    asserter: Optional[Reference] = Field(None, description="주장자")
    note: Optional[List[Annotation]] = Field(None, description="주석")
    reaction: Optional[List[AllergyIntoleranceReaction]] = Field(None, description="반응 목록")
    extension: Optional[List[Extension]] = Field(None, description="확장")


# ================== ADE 데이터 모델 ==================

class CTCAEGradeEnum(str, Enum):
    """CTCAE Grade 열거형"""
    GRADE_0 = "0"
    GRADE_1 = "1"
    GRADE_2 = "2"
    GRADE_3 = "3"
    GRADE_4 = "4"
    GRADE_5 = "5"
    NOT_EVALUATED = "not_evaluated"


class SystemSymptom(BaseModel):
    """시스템별 증상 정보"""
    발생여부: bool = Field(False, description="증상 발생 여부")
    구체적인_증상: Optional[List[str]] = Field(None, description="구체적인 증상 목록")
    CTCAE_grade: Optional[CTCAEGradeEnum] = Field(None, description="CTCAE 등급")


class Symptoms(BaseModel):
    """증상 정보"""
    피부: SystemSymptom = Field(default_factory=SystemSymptom)
    호흡기계: SystemSymptom = Field(default_factory=SystemSymptom)
    소화기계: SystemSymptom = Field(default_factory=SystemSymptom)
    심혈관계: SystemSymptom = Field(default_factory=SystemSymptom)
    신경계: SystemSymptom = Field(default_factory=SystemSymptom)
    아나필락시스: SystemSymptom = Field(default_factory=SystemSymptom)
    기타: SystemSymptom = Field(default_factory=SystemSymptom)


class CulpritDrug(BaseModel):
    """원인 약물 정보"""
    drug_name: Optional[str] = Field(None, description="약물명")
    drug_code: Optional[str] = Field(None, description="약물 코드")
    drug_system: Optional[str] = Field(None, description="약물 시스템")


class DrugTreatment(BaseModel):
    """약물 치료 정보"""
    약물치료여부: bool = Field(False, description="약물 치료 여부")
    치료약물: Optional[List[str]] = Field(None, description="치료 약물 목록")
    응급실_방문여부: bool = Field(False, description="응급실 방문 여부")


class ChallengeTestProtocol(BaseModel):
    """약물 확진검사 프로토콜"""
    검사유형: Optional[str] = Field(None, description="SPT/IDT/경구유발/정맥유발/기타")
    검사방법: Optional[str] = Field(None, description="구체적 프로토콜 설명")
    투여용량: Optional[str] = Field(None, description="용량 정보")
    투여경로: Optional[str] = Field(None, description="경구/정맥/피내/피부 등")


class ChallengeTest(BaseModel):
    """약물 확진검사(Drug Challenge Test) 정보"""
    검사일: Optional[str] = Field(None, description="YYYY-MM-DD")
    검사장소: Optional[str] = Field(None, description="병원명")
    검사약물: Optional[str] = Field(None, description="약물명")
    검사약물_ATC코드: Optional[str] = Field(None, description="ATC 코드")
    검사프로토콜: Optional[ChallengeTestProtocol] = Field(None, description="검사 프로토콜")
    검사결과: Optional[str] = Field(None, description="양성/음성/equivocal/기타")
    결과_onset_분: Optional[int] = Field(None, description="증상 발생까지 시간(분)")
    결과_증상: Optional[str] = Field(None, description="관찰된 증상 상세")
    전처치: Optional[str] = Field(None, description="검사 전 투여한 약물")
    비고: Optional[str] = Field(None, description="추가 정보")
    description_detailed: Optional[str] = Field(None, description="추출 근거가 되는 원본 텍스트 조각")


class ADE(BaseModel):
    """약물부작용(ADE) 정보"""
    agent_name: str = Field(..., description="Agent 이름 (agent1, agent2, agent3)")
    description_detailed: Optional[str] = Field(None, description="상세 설명")
    culprit_drug: Optional[CulpritDrug] = Field(None, description="원인 약물")
    증상_발생일: Optional[str] = Field(None, description="증상 발생일")
    증상_발생시간: Optional[int] = Field(None, description="약물 복용 후 증상 발생까지 시간(분)")
    증상: Optional[Symptoms] = Field(None, description="시스템별 증상")
    증상_CTCAE_grade: Optional[CTCAEGradeEnum] = Field(None, description="전체 CTCAE 등급")
    인과성평가: Optional[str] = Field(None, description="인과성 평가")
    약물치료: Optional[DrugTreatment] = Field(None, description="약물 치료 정보")


class MetaData(BaseModel):
    """메타 데이터"""
    identifier_value: Optional[str] = Field(None, description="식별자 값")
    reference_id: Optional[str] = Field(None, description="참조 ID")
    resource_id: Optional[str] = Field(None, description="리소스 ID")
    onset_date: Optional[str] = Field(None, description="발생일")
    recorded_date: Optional[str] = Field(None, description="기록일")
    note: Optional[str] = Field(None, description="주석")
    description_total: Optional[str] = Field(None, description="전체 설명")


class ProcessedADERecord(BaseModel):
    """처리된 ADE 레코드"""
    meta_data: MetaData = Field(..., description="메타 데이터")
    ADEs: List[ADE] = Field(default_factory=list, description="ADE 목록")
    challenge_tests: List[ChallengeTest] = Field(default_factory=list, description="약물 확진검사 목록")


# ================== Agent 처리 결과 모델 ==================

class Agent1Result(BaseModel):
    """Agent1 (LLM 분석) 처리 결과"""
    resource_id: str
    events: List[ADE]
    raw_description: str
    processing_timestamp: datetime = Field(default_factory=datetime.now)


class Agent2Result(BaseModel):
    """Agent2 (코딩된 값) 처리 결과"""
    resource_id: str
    drugs_symptoms_mapping: List[ADE]
    processing_timestamp: datetime = Field(default_factory=datetime.now)


class Agent3Result(BaseModel):
    """Agent3 (확진검사) 처리 결과"""
    resource_id: str
    confirmation_tests: List[ADE]
    raw_test_description: Optional[str] = None
    processing_timestamp: datetime = Field(default_factory=datetime.now)


# ================== 통합 결과 모델 ==================

class IntegratedResult(BaseModel):
    """통합 처리 결과"""
    resource_id: str
    meta_data: MetaData
    agent1_results: Optional[List[ADE]] = None
    agent2_results: Optional[List[ADE]] = None
    agent3_results: Optional[List[ADE]] = None
    all_ADEs: List[ADE] = Field(default_factory=list)
    processing_summary: Dict[str, Any] = Field(default_factory=dict)


# ================== 출력용 평탄화 모델 ==================

class FlattenedADERecord(BaseModel):
    """Excel 출력용 평탄화된 ADE 레코드"""
    # Meta data
    identifier_value: Optional[str] = None
    reference_id: Optional[str] = None
    resource_id: Optional[str] = None
    onset_date: Optional[str] = None
    recorded_date: Optional[str] = None
    note: Optional[str] = None
    description_total: Optional[str] = None
    
    # ADE basic info
    agent_name: Optional[str] = None
    description_detailed: Optional[str] = None
    
    # Culprit drug
    drug_name: Optional[str] = None
    drug_code: Optional[str] = None
    drug_system: Optional[str] = None
    
    # Symptoms timing
    증상_발생일: Optional[str] = None
    증상_발생시간: Optional[int] = None
    
    # System symptoms (피부)
    피부_발생여부: bool = False
    피부_구체적인_증상: Optional[str] = None
    피부_CTCAE_grade: Optional[str] = None
    
    # System symptoms (호흡기계)
    호흡기계_발생여부: bool = False
    호흡기계_구체적인_증상: Optional[str] = None
    호흡기계_CTCAE_grade: Optional[str] = None
    
    # System symptoms (소화기계)
    소화기계_발생여부: bool = False
    소화기계_구체적인_증상: Optional[str] = None
    소화기계_CTCAE_grade: Optional[str] = None
    
    # System symptoms (심혈관계)
    심혈관계_발생여부: bool = False
    심혈관계_구체적인_증상: Optional[str] = None
    심혈관계_CTCAE_grade: Optional[str] = None
    
    # System symptoms (신경계)
    신경계_발생여부: bool = False
    신경계_구체적인_증상: Optional[str] = None
    신경계_CTCAE_grade: Optional[str] = None
    
    # System symptoms (기타)
    기타_발생여부: bool = False
    기타_구체적인_증상: Optional[str] = None
    기타_CTCAE_grade: Optional[str] = None
    
    # Overall assessment
    증상_CTCAE_grade: Optional[str] = None
    인과성평가: Optional[str] = None
    
    # Drug treatment
    약물치료여부: bool = False
    치료약물: Optional[str] = None
    응급실_방문여부: bool = False


# ================== 설정 모델 ==================

class ProcessingConfig(BaseModel):
    """처리 설정"""
    openai_api_key: str = Field(..., description="OpenAI API 키")
    model_name: str = Field("gpt-5", description="사용할 OpenAI 모델")
    temperature: float = Field(0.1, description="LLM 온도")
    max_tokens: int = Field(4000, description="최대 토큰 수")
    output_dir: str = Field("output", description="출력 디렉토리")
    log_level: str = Field("INFO", description="로그 레벨")
