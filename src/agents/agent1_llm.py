"""
Agent1: LLM 기반 Description 분석
OpenAI API를 사용하여 자유 텍스트에서 ADE 정보 추출
고도화된 증상 키워드 사전과 보조 데이터 구조 적용
"""

import re
import json
import time
import asyncio
import hashlib
from typing import List, Dict, Optional, Any, Set, Generator
from datetime import datetime
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger
from openai import OpenAI
from openai import RateLimitError, APITimeoutError, APIError

from ..models import (
    ADE, CulpritDrug, Symptoms, SystemSymptom, 
    DrugTreatment, CTCAEGradeEnum, AllergyIntolerance,
    ChallengeTest, ChallengeTestProtocol
)
from ..processors.ctcae_grader import CTCAEGrader
from ..processors.drug_classifier import DrugClassifier
from ..config import settings

# agent1_simple.py에서 고도화된 키워드 사전 import
from .agent1_simple import (
    SYMPTOM_KEYWORDS, SYNONYM_GROUPS, SEVERITY_INDICATORS,
    TEMPORAL_PATTERNS, NEGATION_KEYWORDS, UNCERTAINTY_KEYWORDS
)


class RetryConfig:
    """재시도 설정 클래스"""
    def __init__(self, max_retries: int = 3, backoff_factor: float = 2.0, 
                 initial_delay: float = 1.0, max_delay: float = 60.0):
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.initial_delay = initial_delay
        self.max_delay = max_delay


class Agent1Error(Exception):
    """Agent1 전용 에러 클래스"""
    pass


class ExtractionError(Agent1Error):
    """추출 과정에서 발생하는 에러"""
    pass


class APIError(Agent1Error):
    """API 호출 관련 에러"""
    pass


class Agent1LLM:
    """고도화된 LLM 기반 ADE 정보 추출 Agent"""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, 
                 api_key_index: int = 0):
        """
        Agent1 초기화
        
        Args:
            api_key: OpenAI API 키 (없으면 설정에서 가져옴)
            model: 사용할 GPT 모델 (옵션, 기본값: gpt-5)
            api_key_index: 여러 API 키 중 사용할 키의 인덱스
        """
        # 여러 API 키 처리
        self.api_keys = settings.openai_api_keys or []
        if api_key:
            self.api_key = api_key
        elif self.api_keys and api_key_index < len(self.api_keys):
            self.api_key = self.api_keys[api_key_index]
        else:
            self.api_key = settings.openai_api_key
            
        if not self.api_key:
            raise ValueError("OpenAI API 키가 필요합니다")
        
        self.client = OpenAI(api_key=self.api_key)
        self.api_key_index = api_key_index
        
        # 모델 설정 (사용자 지정 > 설정 파일 > 기본값)
        self.model = model or settings.openai_model or "gpt-4o-mini"
        self.primary_model = self.model  # 기본 모델 저장
        
        self.temperature = settings.openai_temperature
        self.max_tokens = settings.openai_max_tokens
        
        self.ctcae_grader = CTCAEGrader()
        self.drug_classifier = DrugClassifier()
        
        # 지원하는 모델 목록
        self.supported_models = {
            'gpt-5': {'max_tokens': 20000, 'cost_per_1k': 0.1},  # 예상 스펙
            'gpt-4.5': {'max_tokens': 8192, 'cost_per_1k': 0.05},  # 예상 스펙
            'gpt-4o': {'max_tokens': 4096, 'cost_per_1k': 0.005},
            'gpt-4o-mini': {'max_tokens': 4096, 'cost_per_1k': 0.00015},
            'gpt-4-turbo': {'max_tokens': 4096, 'cost_per_1k': 0.01},
            'gpt-4': {'max_tokens': 4096, 'cost_per_1k': 0.03},
            'gpt-3.5-turbo': {'max_tokens': 4096, 'cost_per_1k': 0.002},
            'gpt-3.5-turbo-16k': {'max_tokens': 16384, 'cost_per_1k': 0.003}
        }
        
        # 고도화된 키워드 사전 초기화
        self.symptom_keywords = SYMPTOM_KEYWORDS
        self.synonym_groups = SYNONYM_GROUPS
        self.severity_indicators = SEVERITY_INDICATORS
        self.temporal_patterns = TEMPORAL_PATTERNS
        self.negation_keywords = NEGATION_KEYWORDS
        self.uncertainty_keywords = UNCERTAINTY_KEYWORDS
        
        # 에러 처리 및 재시도 설정
        self.retry_config = RetryConfig()
        self.fallback_enabled = True  # Fallback 메커니즘 활성화
        self.error_stats = {
            'api_errors': 0,
            'extraction_errors': 0,
            'retry_attempts': 0,
            'fallback_used': 0
        }
        
        # 성능 최적화 설정
        self.cache_enabled = True
        self.cache_size = 1000
        self.parallel_processing = True
        self.max_workers = 4
        self.batch_size = 10
        
        # 캐시 초기화
        self._cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # 토큰 사용량 추적
        self.token_usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }
        
        logger.info(f"Agent1 LLM 고도화 버전 초기화 완료 (모델: {self.model})")
    
    def _model_fallback_chain(self, primary: str) -> List[str]:
        """
        모델 폴백 체인 생성
        
        Args:
            primary: 기본 모델명
            
        Returns:
            폴백 모델 리스트
        """
        chain_pref = {
            "gpt-5": ["gpt-4.5", "gpt-4o", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
            "gpt-4.5": ["gpt-4o", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
            "gpt-4o": ["gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
            "gpt-4o-mini": ["gpt-4o", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
            "gpt-4-turbo": ["gpt-4", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
            "gpt-4": ["gpt-4-turbo", "gpt-3.5-turbo-16k", "gpt-3.5-turbo"],
        }
        tail = ["gpt-3.5-turbo-16k", "gpt-3.5-turbo"]
        seq = chain_pref.get(primary, []) + tail
        return [m for m in seq if m in self.supported_models and m != primary]
    
    def process_allergy(self, allergy: AllergyIntolerance) -> tuple[List[ADE], List[ChallengeTest]]:
        """
        AllergyIntolerance 리소스 처리
        
        Args:
            allergy: AllergyIntolerance 객체
            
        Returns:
            추출된 ADE 목록과 Challenge Test 목록의 튜플
        """
        ade_list = []
        challenge_test_list = []
        
        if not allergy.reaction:
            return ade_list, challenge_test_list
        
        for reaction in allergy.reaction:
            if reaction.description:
                # 1. Challenge Test 텍스트와 ADE 텍스트 분리
                clean_description, challenge_text = self._split_challenge_test_text(reaction.description)

                # 2. ADE 이벤트 추출 (Challenge Test가 제거된 텍스트 사용)
                if clean_description:
                    events = self._extract_ade_events(clean_description)
                    for event in events:
                        # 각 이벤트를 ADE 객체로 변환
                        ade = self._create_ade_from_event(event, clean_description)
                        if ade:
                            ade_list.append(ade)
                
                # 3. Challenge Test 추출 (분리된 Challenge Test 텍스트 사용)
                if challenge_text:
                    challenge_tests = self._extract_challenge_tests_with_llm(challenge_text)
                    challenge_test_list.extend(challenge_tests)
        
        return ade_list, challenge_test_list
    
    def _extract_ade_events(self, description: str) -> Generator[Dict[str, Any], None, None]:
        """
        전체 설명에서 날짜별로 ADE 이벤트를 추출
        """
        if not description:
            return

        # 이제 이 함수는 challenge test가 제거된 clean_description을 받으므로, 내부에서 분리할 필요 없음
        clean_description = description
        
        # 2. 날짜를 기준으로 이벤트 분리 (정규식 개선)
        # 'YY.MM.DD 또는 YYYY.MM.DD 형식의 날짜를 인식
        parts = re.split(r"('?\\d{2,4}[\\.\\/-]\\d{1,2}[\\.\\/-]\\d{1,2})", clean_description)
        
        if len(parts) <= 1:
            # 날짜가 없는 경우, 전체를 단일 이벤트로 처리
            logger.debug("날짜가 없어 전체를 단일 이벤트로 처리")
            extracted_event = self._extract_event_with_llm(clean_description, None, full_description=clean_description)
            if extracted_event:
                yield extracted_event
            return

        # parts[0]는 첫 날짜 이전의 텍스트이므로 무시
        # parts[1], parts[3], ... 은 날짜
        # parts[2], parts[4], ... 은 이벤트 텍스트
        for i in range(1, len(parts), 2):
            event_date = parts[i]
            event_text = parts[i+1].strip()
            
            if not event_text or event_text.isspace():
                continue

            # 3. 각 이벤트에 대해 LLM 기반 추출 수행
            # 전체 문맥(clean_description)과 함께 전달하여 정확도 향상
            extracted_event = self._extract_event_with_llm(
                event_text=event_text, 
                event_date=self._normalize_date(event_date),
                full_description=clean_description
            )
            if extracted_event:
                yield extracted_event
    
    def _normalize_date(self, date_str: str) -> str:
        """
        날짜 형식 정규화
        
        Args:
            date_str: 원본 날짜 문자열 (예: '23.10.10')
            
        Returns:
            정규화된 날짜 문자열 (예: '2023-10-10')
        """
        try:
            # 다양한 구분자 처리
            date_str = date_str.replace('.', '-').replace('/', '-')
            
            # YY-MM-DD 형식인 경우 20XX로 변환
            parts = date_str.split('-')
            if len(parts) == 3:
                year, month, day = parts
                if len(year) == 2:
                    year = '20' + year
                return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
            
            return date_str
        except:
            return date_str
    
    def _extract_event_with_llm(self, event_text: str, 
                               event_date: Optional[str],
                               full_description: str) -> Optional[Dict[str, Any]]:
        """
        LLM을 사용하여 이벤트 정보 추출 (재시도 로직 포함)
        
        Args:
            event_text: 이벤트 설명 텍스트
            event_date: 이벤트 날짜
            full_description: 전체 설명 텍스트
            
        Returns:
            추출된 이벤트 정보
        """
        # 캐시 확인
        cache_key = self._generate_cache_key(event_text, event_date)
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            logger.debug("캐시에서 결과 반환")
            return cached_result
        
        for attempt in range(self.retry_config.max_retries + 1):
            try:
                prompt = self._create_extraction_prompt(event_text, event_date, full_description)
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "당신은 의무기록에서 약물 부작용 정보를 구조화하여 추출하는 전문 AI 어시스턴트입니다. CTCAE 기준을 잘 알고 있으며, WHO-UMC 인과성 평가 기준을 정확히 적용할 수 있습니다."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_completion_tokens=self.max_tokens,
                    response_format={"type": "json_object"}
                )
                
                # 토큰 사용량 추적
                if hasattr(response, 'usage'):
                    self.token_usage['prompt_tokens'] = getattr(self, 'token_usage', {}).get('prompt_tokens', 0) + response.usage.prompt_tokens
                    self.token_usage['completion_tokens'] = getattr(self, 'token_usage', {}).get('completion_tokens', 0) + response.usage.completion_tokens
                    self.token_usage['total_tokens'] = getattr(self, 'token_usage', {}).get('total_tokens', 0) + response.usage.total_tokens
                    logger.debug(f"토큰 사용량 - 프롬프트: {response.usage.prompt_tokens}, 완성: {response.usage.completion_tokens}")
                
                result = json.loads(response.choices[0].message.content)
                logger.debug(f"LLM 응답: {json.dumps(result, ensure_ascii=False, indent=2)[:500]}...")  # 처음 500자만 로깅
                
                # LLM 응답 구조를 내부 구조로 변환
                # 기본값 설정을 통해 NaN 방지
                culprit_drug_raw = result.get('culprit_drug', {})
                if not isinstance(culprit_drug_raw, dict):
                    culprit_drug_raw = {}
                
                # 원인 약물 처리 - 빈 값이면 기본값 사용
                culprit_drug = {
                    'drug_name': culprit_drug_raw.get('drug_name') or culprit_drug_raw.get('name') or '',
                    'drug_code': culprit_drug_raw.get('drug_code') or culprit_drug_raw.get('code'),
                    'drug_system': culprit_drug_raw.get('drug_system') or culprit_drug_raw.get('system')
                } if culprit_drug_raw else None
                
                # description_detailed 처리 - 빈 값이면 event_text 사용
                description_detailed = result.get('description_detailed')
                if not description_detailed or description_detailed == 'null':
                    description_detailed = event_text
                
                transformed_result = {
                    'event_text': event_text,
                    'event_date': result.get('증상_발생일') or event_date,
                    'description_detailed': description_detailed,
                    'culprit_drug': culprit_drug,
                    'onset_time_minutes': result.get('증상_발생시간_분'),
                    'causality': result.get('인과성평가'),
                    'symptoms': {},
                    'treatment': None
                }
                
                # 증상 데이터 변환
                if result.get('증상'):
                    symptoms_raw = result['증상']
                    system_map = {
                        '피부': 'skin',
                        '호흡기계': 'respiratory', 
                        '소화기계': 'gastrointestinal',
                        '심혈관계': 'cardiovascular',
                        '순환기계': 'cardiovascular',  # 순환기계도 심혈관계로 매핑
                        '신경계': 'nervous',
                        '아나필락시스': 'anaphylaxis',
                        '기타': 'other'
                    }
                    
                    for kor_system, eng_system in system_map.items():
                        if kor_system in symptoms_raw:
                            system_data = symptoms_raw[kor_system]
                            if system_data.get('발생여부') and system_data.get('구체적인_증상'):
                                transformed_result['symptoms'][eng_system] = system_data['구체적인_증상']
                
                # 치료 정보 변환
                if result.get('약물치료'):
                    treatment = result['약물치료']
                    transformed_result['treatment'] = {
                        'medications': treatment.get('치료약물_목록', []),
                        'er_visit': treatment.get('응급실_방문여부', False),
                        'hospitalization': treatment.get('입원여부', False)
                    }
                
                # 캐시에 저장
                self._set_cache(cache_key, transformed_result)
                
                logger.debug(f"LLM 추출 성공 (시도 {attempt + 1})")
                return transformed_result
                
            except (RateLimitError, APITimeoutError) as e:
                self.error_stats['api_errors'] += 1
                self.error_stats['retry_attempts'] += 1
                
                if attempt < self.retry_config.max_retries:
                    delay = min(
                        self.retry_config.initial_delay * (self.retry_config.backoff_factor ** attempt),
                        self.retry_config.max_delay
                    )
                    logger.warning(f"API 에러 발생, {delay}초 후 재시도 (시도 {attempt + 1}/{self.retry_config.max_retries + 1}): {e}")
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"API 에러로 인한 최종 실패: {e}")
                    break
                    
            except json.JSONDecodeError as e:
                self.error_stats['extraction_errors'] += 1
                logger.error(f"JSON 파싱 에러: {e}")
                break
                
            except Exception as e:
                self.error_stats['extraction_errors'] += 1
                logger.error(f"예상치 못한 에러: {e}")
                break
        
        # Fallback 메커니즘 사용
        if self.fallback_enabled:
            logger.info("Fallback 메커니즘 사용: 규칙 기반 추출으로 전환")
            self.error_stats['fallback_used'] += 1
            return self._extract_event_fallback(event_text, event_date)
        
        return None
    
    def _create_extraction_prompt(self, event_text: str, event_date: Optional[str], full_description: str) -> str:
        """
        ADE 추출을 위한 LLM 프롬프트 생성 (고도화 버전)
        
        Args:
            event_text: 특정 이벤트 관련 텍스트 조각
            event_date: 이벤트 발생일
            full_description: 전체 설명 텍스트
            
        Returns:
            생성된 프롬프트 문자열
        """
        return f"""
[CONTEXT]
Here is the full patient allergy record:
---
{full_description}
---

[TASK]
Your task is to analyze the full record in [CONTEXT] and extract detailed information for a SINGLE adverse event.

[FOCUS]
Focus ONLY on the event that occurred around the date "{event_date}". The text snippet related to this event is: "{event_text}".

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
    "description_detailed": "이 특정 이벤트에 대한 상세 설명 (반드시 한글로 작성)",
    "culprit_drug": {{
        "drug_name": "...",
        "drug_code": "...",
        "drug_system": "..."
    }},
    "증상_발생일": "YYYY-MM-DD",
    "증상_발생시간_분": integer or null,
    "증상": {{
        "피부": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "호흡기계": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "소화기계": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "심혈관계": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "신경계": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "아나필락시스": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}},
        "기타": {{"발생여부": boolean, "구체적인_증상": ["..."], "CTCAE_grade": "..."}}
    }},
    "인과성평가": "확실함/상당히 확실함/가능성 있음/가능성 적음/평가 곤란/자료 부족/해당 없음",
    "약물치료": {{
        "약물치료여부": boolean,
        "치료약물": ["...", "..."],
        "응급실_방문여부": boolean
    }}
}}
"""
    
    def _create_ade_from_event(self, event_info: Dict[str, Any], 
                              original_description: str) -> Optional[ADE]:
        """
        이벤트 정보로부터 ADE 객체 생성
        
        Args:
            event_info: LLM이 추출한 이벤트 정보
            original_description: 원본 설명 텍스트
            
        Returns:
            ADE 객체 또는 None
        """
        try:
            ade = ADE(agent_name="agent1")
            
            # 상세 설명 (개별 이벤트만) - event_text 또는 description_detailed 사용
            description = event_info.get('description_detailed') or event_info.get('event_text', '')
            if description and description != 'null' and description != 'nan':
                ade.description_detailed = description
            else:
                ade.description_detailed = event_info.get('event_text', '')
            
            # 원인 약물 - None이 아니고 유효한 정보가 있을 때만 설정
            if event_info.get('culprit_drug'):
                drug_info = event_info['culprit_drug']
                # 약물명이 있을 때만 CulpritDrug 생성
                drug_name = drug_info.get('drug_name') or drug_info.get('name', '')
                if drug_name and drug_name not in ['null', 'nan', '', 'None']:
                    ade.culprit_drug = CulpritDrug(
                        drug_name=drug_name,
                        drug_code=drug_info.get('drug_code') or drug_info.get('code'),
                        drug_system=drug_info.get('drug_system') or drug_info.get('system')
                    )
                else:
                    logger.warning(f"약물명이 없어서 culprit_drug 생성 건너뜀: {drug_info}")
            
            # 증상 발생일
            ade.증상_발생일 = event_info.get('event_date')
            
            # 증상 발생 시간 (분)
            ade.증상_발생시간 = event_info.get('onset_time_minutes')
            
            # 시스템별 증상 및 CTCAE grading
            if event_info.get('symptoms'):
                ade.증상 = self._process_symptoms(event_info['symptoms'], original_description)
                ade.증상_CTCAE_grade = self.ctcae_grader.calculate_overall_grade(ade.증상)
            
            # 인과성 평가
            ade.인과성평가 = event_info.get('causality')
            
            # 약물 치료
            if event_info.get('treatment'):
                ade.약물치료 = self._process_treatment(event_info['treatment'])
            
            return ade
            
        except Exception as e:
            logger.error(f"ADE 생성 실패: {e}")
            return None
    
    def _process_symptoms(self, symptoms_dict: Dict[str, List[str]], 
                         description: str) -> Symptoms:
        """
        증상 정보 처리 및 CTCAE grading
        
        Args:
            symptoms_dict: 시스템별 증상 딕셔너리
            description: 원본 설명 (컨텍스트용)
            
        Returns:
            Symptoms 객체
        """
        symptoms = Symptoms()
        
        # 시스템 매핑 (anaphylaxis 추가)
        system_mapping = {
            'skin': '피부',
            'respiratory': '호흡기계',
            'gastrointestinal': '소화기계',
            'cardiovascular': '심혈관계',
            'nervous': '신경계',
            'anaphylaxis': '아나필락시스',
            'other': '기타'
        }
        
        for eng_system, kor_system in system_mapping.items():
            symptom_list = symptoms_dict.get(eng_system, [])
            
            if symptom_list:
                system_symptom = SystemSymptom()
                system_symptom.발생여부 = True
                system_symptom.구체적인_증상 = symptom_list
                
                # CTCAE grading
                symptom_text = ' '.join(symptom_list)
                grade = self.ctcae_grader.grade_symptom_severity(symptom_text)
                system_symptom.CTCAE_grade = grade
                
                setattr(symptoms, kor_system, system_symptom)
        
        # 특별 규칙 적용
        symptoms = self.ctcae_grader.apply_specific_rules(symptoms, description)
        
        return symptoms
    
    def _process_treatment(self, treatment_info: Dict[str, Any]) -> DrugTreatment:
        """
        치료 정보 처리
        
        Args:
            treatment_info: 치료 정보 딕셔너리
            
        Returns:
            DrugTreatment 객체
        """
        treatment = DrugTreatment()
        
        drugs = treatment_info.get('drugs', [])
        if drugs:
            treatment.약물치료여부 = True
            treatment.치료약물 = drugs
        
        treatment.응급실_방문여부 = treatment_info.get('er_visit', False)
        
        # 입원 여부도 응급실 방문으로 간주
        if treatment_info.get('hospitalization'):
            treatment.응급실_방문여부 = True
        
        return treatment
    
    def _extract_challenge_tests(self, description: str) -> List[ChallengeTest]:
        """
        Description에서 약물 확진검사 정보 추출
        
        Args:
            description: 반응 설명 텍스트
            
        Returns:
            ChallengeTest 객체 목록
        """
        # 확진검사 관련 키워드 확인
        test_keywords = [
            '확진검사', 'challenge test', 'provocation test', 
            'SPT', 'skin prick test', '피부반응검사', '피부단자검사',
            'IDT', 'intradermal test', '피내반응검사',
            '유발검사', 'oral challenge', '경구유발', '정맥유발',
            'patch test', '패치테스트'
        ]
        
        # 키워드가 없으면 빈 리스트 반환
        if not any(keyword.lower() in description.lower() for keyword in test_keywords):
            return []
        
        # LLM으로 추출
        challenge_tests = self._extract_challenge_tests_with_llm(description)
        return challenge_tests
    
    def _extract_challenge_tests_with_llm(self, text: str) -> List[ChallengeTest]:
        """
        LLM을 사용하여 Challenge Test 정보 추출
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            ChallengeTest 객체 목록
        """
        try:
            prompt = self._create_challenge_test_prompt(text)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "당신은 의무기록에서 약물 알레르기 확진검사 정보를 구조화하여 추출하는 전문 AI 어시스턴트입니다."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # JSON 결과를 ChallengeTest 객체로 변환
            challenge_tests = []
            for test_data in result.get('challenge_tests', []):
                challenge_test = self._create_challenge_test_from_data(test_data)
                if challenge_test:
                    challenge_tests.append(challenge_test)
            
            return challenge_tests
            
        except Exception as e:
            logger.error(f"Challenge Test 추출 실패: {e}")
            return []
    
    def _create_challenge_test_prompt(self, text: str) -> str:
        """
        Challenge Test 추출을 위한 LLM 프롬프트 생성
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            프롬프트 문자열
        """
        return f"""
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
"""
    
    def _create_challenge_test_from_data(self, test_data: Dict[str, Any]) -> Optional[ChallengeTest]:
        """
        검사 데이터로부터 ChallengeTest 객체 생성
        
        Args:
            test_data: LLM이 추출한 검사 데이터
            
        Returns:
            ChallengeTest 객체 또는 None
        """
        try:
            # 프로토콜 정보 처리
            protocol_data = test_data.get('검사프로토콜', {})
            protocol = None
            if protocol_data:
                protocol = ChallengeTestProtocol(
                    검사유형=protocol_data.get('검사유형'),
                    검사방법=protocol_data.get('검사방법'),
                    투여용량=protocol_data.get('투여용량'),
                    투여경로=protocol_data.get('투여경로')
                )
            
            # 결과_onset_분 처리 (문자열 'null' 또는 'None'을 None으로 변환)
            onset_minutes = test_data.get('결과_onset_분')
            if isinstance(onset_minutes, str):
                if onset_minutes.lower() in ['null', 'none', '']:
                    onset_minutes = None
                else:
                    try:
                        onset_minutes = int(onset_minutes)
                    except (ValueError, TypeError):
                        onset_minutes = None
            
            # ChallengeTest 객체 생성
            challenge_test = ChallengeTest(
                검사일=test_data.get('검사일'),
                검사장소=test_data.get('검사장소'),
                검사약물=test_data.get('검사약물'),
                검사약물_ATC코드=test_data.get('검사약물_ATC코드'),
                검사프로토콜=protocol,
                검사결과=test_data.get('검사결과'),
                결과_onset_분=onset_minutes,
                결과_증상=test_data.get('결과_증상'),
                전처치=test_data.get('전처치'),
                비고=test_data.get('비고'),
                description_detailed=test_data.get('description_detailed') # 필드 추가
            )
            
            return challenge_test
            
        except Exception as e:
            logger.error(f"ChallengeTest 객체 생성 실패: {e}")
            return None
    
    def process_batch(self, allergies: List[AllergyIntolerance]) -> tuple[Dict[str, List[ADE]], Dict[str, List[ChallengeTest]]]:
        """
        여러 AllergyIntolerance 배치 처리 (강화된 에러 처리)
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            리소스 ID별 ADE 목록과 Challenge Test 목록의 튜플
        """
        ade_results = {}
        challenge_test_results = {}
        failed_items = []
        
        logger.info(f"Agent1 배치 처리 시작: {len(allergies)}개 항목")
        
        for i, allergy in enumerate(allergies):
            try:
                logger.info(f"Agent1 처리 중 ({i+1}/{len(allergies)}): {allergy.id}")
                ade_list, challenge_test_list = self.process_allergy(allergy)
                ade_results[allergy.id] = ade_list
                challenge_test_results[allergy.id] = challenge_test_list
                logger.info(f"Agent1 추출 완료: {len(ade_list)}개 ADE, {len(challenge_test_list)}개 Challenge Test")
                
            except Exception as e:
                logger.error(f"항목 {allergy.id} 처리 실패: {e}")
                failed_items.append({
                    'id': allergy.id,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
                # 실패한 항목은 빈 리스트로 처리
                ade_results[allergy.id] = []
                challenge_test_results[allergy.id] = []
        
        # 에러 통계 로깅
        error_stats = self.get_error_stats()
        logger.info(f"배치 처리 완료 - 성공: {len(ade_results) - len(failed_items)}, 실패: {len(failed_items)}")
        logger.info(f"에러 통계: {error_stats}")
        
        if failed_items:
            logger.warning(f"실패한 항목들: {failed_items}")
        
        return ade_results, challenge_test_results
    
    def _generate_symptom_examples(self) -> str:
        """
        증상 키워드 예시 생성
        
        Returns:
            예시 문자열
        """
        examples = []
        
        for system, keywords in self.symptom_keywords.items():
            # 각 시스템에서 대표적인 키워드 3-5개 선택
            representative_keywords = keywords[:5] if len(keywords) >= 5 else keywords
            examples.append(f"   {system}: {', '.join(representative_keywords)}")
        
        return "증상 키워드 예시:\n" + "\n".join(examples)
    
    def _extract_event_fallback(self, event_text: str, 
                               event_date: Optional[str]) -> Optional[Dict[str, Any]]:
        """
        Fallback 메커니즘: 규칙 기반 추출 (agent1_simple 로직 사용)
        
        Args:
            event_text: 이벤트 설명 텍스트
            event_date: 이벤트 날짜
            
        Returns:
            추출된 이벤트 정보
        """
        try:
            # agent1_simple의 로직을 사용하여 기본적인 정보 추출
            from .agent1_simple import Agent1Simple
            simple_agent = Agent1Simple()
            
            # 간단한 이벤트 정보 구조 생성
            event_info = {
                'event_date': event_date,
                'culprit_drug': {'name': None, 'code': None, 'system': None},
                'onset_time_text': None,
                'onset_time_minutes': None,
                'symptoms': {
                    'skin': [],
                    'respiratory': [],
                    'gastrointestinal': [],
                    'cardiovascular': [],
                    'nervous': [],
                    'anaphylaxis': [],
                    'other': []
                },
                'severity_text': None,
                'treatment': {'drugs': [], 'er_visit': False, 'hospitalization': False},
                'causality': None,
                'confidence': 0.5  # Fallback은 낮은 신뢰도
            }
            
            # 약물명 추출
            drug_patterns = [
                r'(\w+)\s*->',  # 약물명 ->
                r'(\w+)\s*복용',  # 약물명 복용
                r'(\w+)\s*주사',  # 약물명 주사
            ]
            
            for pattern in drug_patterns:
                match = re.search(pattern, event_text)
                if match:
                    event_info['culprit_drug']['name'] = match.group(1)
                    break
            
            # 시간 정보 추출
            temporal_info = simple_agent._extract_temporal_info(event_text)
            event_info['onset_time_text'] = temporal_info['text']
            event_info['onset_time_minutes'] = temporal_info['minutes']
            
            # 증상 추출
            for system, keywords in self.symptom_keywords.items():
                for keyword in keywords:
                    if keyword.lower() in event_text.lower():
                        standardized_symptom = simple_agent._standardize_symptom(keyword)
                        if standardized_symptom not in event_info['symptoms'][system]:
                            event_info['symptoms'][system].append(standardized_symptom)
            
            # 중증도 추출
            event_info['severity_text'] = simple_agent._extract_severity(event_text)
            
            # 치료 정보 추출
            simple_agent._extract_treatment_info(event_text, event_info)
            
            logger.info("Fallback 추출 완료")
            return event_info
            
        except Exception as e:
            logger.error(f"Fallback 추출 실패: {e}")
            return None
    
    def get_error_stats(self) -> Dict[str, int]:
        """
        에러 통계 반환
        
        Returns:
            에러 통계 딕셔너리
        """
        return self.error_stats.copy()
    
    def reset_error_stats(self) -> None:
        """에러 통계 초기화"""
        self.error_stats = {
            'api_errors': 0,
            'extraction_errors': 0,
            'retry_attempts': 0,
            'fallback_used': 0
        }
    
    def set_retry_config(self, max_retries: int = None, backoff_factor: float = None,
                        initial_delay: float = None, max_delay: float = None) -> None:
        """
        재시도 설정 변경
        
        Args:
            max_retries: 최대 재시도 횟수
            backoff_factor: 지수 백오프 계수
            initial_delay: 초기 지연 시간
            max_delay: 최대 지연 시간
        """
        if max_retries is not None:
            self.retry_config.max_retries = max_retries
        if backoff_factor is not None:
            self.retry_config.backoff_factor = backoff_factor
        if initial_delay is not None:
            self.retry_config.initial_delay = initial_delay
        if max_delay is not None:
            self.retry_config.max_delay = max_delay
        
        logger.info(f"재시도 설정 업데이트: {self.retry_config.__dict__}")
    
    def enable_fallback(self, enabled: bool = True) -> None:
        """
        Fallback 메커니즘 활성화/비활성화
        
        Args:
            enabled: Fallback 활성화 여부
        """
        self.fallback_enabled = enabled
        logger.info(f"Fallback 메커니즘 {'활성화' if enabled else '비활성화'}")
    
    def _generate_cache_key(self, text: str, date: Optional[str]) -> str:
        """
        캐시 키 생성
        
        Args:
            text: 텍스트
            date: 날짜
            
        Returns:
            캐시 키
        """
        content = f"{text}_{date or ''}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """
        캐시에서 데이터 조회
        
        Args:
            cache_key: 캐시 키
            
        Returns:
            캐시된 데이터 또는 None
        """
        if not self.cache_enabled:
            return None
        
        if cache_key in self._cache:
            self._cache_hits += 1
            logger.debug(f"캐시 히트: {cache_key[:8]}...")
            return self._cache[cache_key]
        
        self._cache_misses += 1
        return None
    
    def _set_cache(self, cache_key: str, data: Dict[str, Any]) -> None:
        """
        캐시에 데이터 저장
        
        Args:
            cache_key: 캐시 키
            data: 저장할 데이터
        """
        if not self.cache_enabled:
            return
        
        # 캐시 크기 제한
        if len(self._cache) >= self.cache_size:
            # 가장 오래된 항목 제거 (FIFO)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        
        self._cache[cache_key] = data
        logger.debug(f"캐시 저장: {cache_key[:8]}...")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        캐시 통계 반환
        
        Returns:
            캐시 통계 딕셔너리
        """
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total_requests if total_requests > 0 else 0
        
        return {
            'cache_enabled': self.cache_enabled,
            'cache_size': len(self._cache),
            'max_cache_size': self.cache_size,
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'hit_rate': hit_rate
        }
    
    def clear_cache(self) -> None:
        """캐시 초기화"""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        logger.info("캐시 초기화 완료")
    
    def process_batch_parallel(self, allergies: List[AllergyIntolerance]) -> tuple[Dict[str, List[ADE]], Dict[str, List[ChallengeTest]]]:
        """
        병렬 배치 처리 (여러 API 키 지원)
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            리소스 ID별 ADE 목록과 Challenge Test 목록의 튜플
        """
        if not self.parallel_processing:
            return self.process_batch(allergies)
        
        ade_results = {}
        challenge_test_results = {}
        failed_items = []
        
        logger.info(f"Agent1 병렬 배치 처리 시작: {len(allergies)}개 항목 (워커: {self.max_workers})")
        
        # 사용 가능한 API 키 수 확인
        num_api_keys = len(self.api_keys) if self.api_keys else 1
        logger.info(f"사용 가능한 API 키: {num_api_keys}개")
        
        # 배치 단위로 처리
        batches = [allergies[i:i + self.batch_size] for i in range(0, len(allergies), self.batch_size)]
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 각 배치에 대해 병렬 처리 (API 키 순환 사용)
            future_to_batch = {}
            for i, batch in enumerate(batches):
                # API 키 인덱스 순환
                api_key_idx = i % num_api_keys if num_api_keys > 1 else self.api_key_index
                future = executor.submit(self._process_batch_chunk_with_api_key, batch, api_key_idx)
                future_to_batch[future] = batch
            
            for future in as_completed(future_to_batch):
                batch = future_to_batch[future]
                try:
                    batch_ade_results, batch_challenge_results = future.result()
                    ade_results.update(batch_ade_results)
                    challenge_test_results.update(batch_challenge_results)
                except Exception as e:
                    logger.error(f"배치 처리 실패: {e}")
                    # 실패한 배치의 항목들을 개별적으로 처리
                    for allergy in batch:
                        try:
                            ade_list, challenge_test_list = self.process_allergy(allergy)
                            ade_results[allergy.id] = ade_list
                            challenge_test_results[allergy.id] = challenge_test_list
                        except Exception as item_error:
                            logger.error(f"항목 {allergy.id} 처리 실패: {item_error}")
                            failed_items.append({
                                'id': allergy.id,
                                'error': str(item_error),
                                'timestamp': datetime.now().isoformat()
                            })
                            ade_results[allergy.id] = []
                            challenge_test_results[allergy.id] = []
        
        # 에러 통계 로깅
        error_stats = self.get_error_stats()
        cache_stats = self.get_cache_stats()
        
        logger.info(f"병렬 배치 처리 완료 - 성공: {len(ade_results) - len(failed_items)}, 실패: {len(failed_items)}")
        logger.info(f"에러 통계: {error_stats}")
        logger.info(f"캐시 통계: {cache_stats}")
        
        if failed_items:
            logger.warning(f"실패한 항목들: {failed_items}")
        
        return ade_results, challenge_test_results
    
    def _process_batch_chunk(self, batch: List[AllergyIntolerance]) -> tuple[Dict[str, List[ADE]], Dict[str, List[ChallengeTest]]]:
        """
        배치 청크 처리
        
        Args:
            batch: AllergyIntolerance 배치
            
        Returns:
            리소스 ID별 ADE 목록과 Challenge Test 목록의 튜플
        """
        ade_results = {}
        challenge_test_results = {}
        
        for allergy in batch:
            try:
                ade_list, challenge_test_list = self.process_allergy(allergy)
                ade_results[allergy.id] = ade_list
                challenge_test_results[allergy.id] = challenge_test_list
            except Exception as e:
                logger.error(f"항목 {allergy.id} 처리 실패: {e}")
                ade_results[allergy.id] = []
                challenge_test_results[allergy.id] = []
        
        return ade_results, challenge_test_results
    
    def set_performance_config(self, cache_enabled: bool = None, cache_size: int = None,
                             parallel_processing: bool = None, max_workers: int = None,
                             batch_size: int = None) -> None:
        """
        성능 설정 변경
        
        Args:
            cache_enabled: 캐시 활성화 여부
            cache_size: 캐시 크기
            parallel_processing: 병렬 처리 활성화 여부
            max_workers: 최대 워커 수
            batch_size: 배치 크기
        """
        if cache_enabled is not None:
            self.cache_enabled = cache_enabled
        if cache_size is not None:
            self.cache_size = cache_size
        if parallel_processing is not None:
            self.parallel_processing = parallel_processing
        if max_workers is not None:
            self.max_workers = max_workers
        if batch_size is not None:
            self.batch_size = batch_size
        
        logger.info(f"성능 설정 업데이트: 캐시={self.cache_enabled}, 병렬={self.parallel_processing}, 워커={self.max_workers}")
    
    def validate_extraction_result(self, result: Dict[str, Any], 
                                 original_text: str) -> Dict[str, Any]:
        """
        추출 결과 검증 및 품질 평가
        
        Args:
            result: LLM이 추출한 결과
            original_text: 원본 텍스트
            
        Returns:
            검증 결과 및 품질 점수
        """
        validation_result = {
            'is_valid': True,
            'quality_score': 0.0,
            'confidence_score': 0.0,
            'warnings': [],
            'errors': [],
            'suggestions': []
        }
        
        try:
            # 기본 구조 검증
            required_fields = ['culprit_drug', 'symptoms', 'treatment']
            for field in required_fields:
                if field not in result:
                    validation_result['errors'].append(f"필수 필드 누락: {field}")
                    validation_result['is_valid'] = False
            
            # 약물명 검증
            if result.get('culprit_drug', {}).get('name'):
                drug_name = result['culprit_drug']['name']
                if len(drug_name) < 2:
                    validation_result['warnings'].append("약물명이 너무 짧습니다")
                elif not any(char.isalpha() for char in drug_name):
                    validation_result['warnings'].append("약물명에 문자가 포함되어야 합니다")
            
            # 증상 검증
            symptoms = result.get('symptoms', {})
            total_symptoms = sum(len(symptom_list) for symptom_list in symptoms.values())
            
            if total_symptoms == 0:
                validation_result['warnings'].append("추출된 증상이 없습니다")
            elif total_symptoms > 20:
                validation_result['warnings'].append("추출된 증상이 너무 많습니다")
            
            # 시간 정보 검증
            onset_time = result.get('onset_time_minutes')
            if onset_time is not None:
                if onset_time < 0:
                    validation_result['errors'].append("음수 시간은 유효하지 않습니다")
                    validation_result['is_valid'] = False
                elif onset_time > 10080:  # 7일
                    validation_result['warnings'].append("시간이 너무 깁니다 (7일 초과)")
            
            # 중증도 검증
            severity = result.get('severity_text')
            if severity and severity not in ['mild', 'moderate', 'severe']:
                validation_result['warnings'].append(f"알 수 없는 중증도: {severity}")
            
            # 신뢰도 검증
            confidence = result.get('confidence', 0.0)
            if confidence < 0.0 or confidence > 1.0:
                validation_result['errors'].append("신뢰도는 0.0-1.0 범위여야 합니다")
                validation_result['is_valid'] = False
            
            # 품질 점수 계산
            quality_score = self._calculate_quality_score(result, original_text)
            validation_result['quality_score'] = quality_score
            validation_result['confidence_score'] = confidence
            
            # 일관성 검증
            consistency_issues = self._check_consistency(result, original_text)
            validation_result['warnings'].extend(consistency_issues)
            
            # 개선 제안
            suggestions = self._generate_suggestions(result, original_text)
            validation_result['suggestions'] = suggestions
            
        except Exception as e:
            validation_result['errors'].append(f"검증 과정에서 오류 발생: {e}")
            validation_result['is_valid'] = False
        
        return validation_result
    
    def _calculate_quality_score(self, result: Dict[str, Any], 
                                 original_text: str) -> float:
        """
        품질 점수 계산
        
        Args:
            result: 추출 결과
            original_text: 원본 텍스트
            
        Returns:
            품질 점수 (0.0-1.0)
        """
        score = 0.0
        max_score = 0.0
        
        # 약물명 점수 (20점)
        max_score += 20
        if result.get('culprit_drug', {}).get('name'):
            drug_name = result['culprit_drug']['name']
            if len(drug_name) >= 2 and any(char.isalpha() for char in drug_name):
                score += 20
            elif len(drug_name) >= 2:
                score += 10
        
        # 증상 점수 (30점)
        max_score += 30
        symptoms = result.get('symptoms', {})
        total_symptoms = sum(len(symptom_list) for symptom_list in symptoms.values())
        if total_symptoms > 0:
            score += min(30, total_symptoms * 5)  # 증상당 5점, 최대 30점
        
        # 시간 정보 점수 (15점)
        max_score += 15
        if result.get('onset_time_minutes') is not None:
            score += 15
        elif result.get('onset_time_text'):
            score += 10
        
        # 중증도 점수 (15점)
        max_score += 15
        if result.get('severity_text'):
            score += 15
        
        # 치료 정보 점수 (10점)
        max_score += 10
        treatment = result.get('treatment', {})
        if treatment.get('drugs') or treatment.get('er_visit') or treatment.get('hospitalization'):
            score += 10
        
        # 신뢰도 점수 (10점)
        max_score += 10
        confidence = result.get('confidence', 0.0)
        score += confidence * 10
        
        return score / max_score if max_score > 0 else 0.0
    
    def _check_consistency(self, result: Dict[str, Any], 
                          original_text: str) -> List[str]:
        """
        일관성 검사
        
        Args:
            result: 추출 결과
            original_text: 원본 텍스트
            
        Returns:
            일관성 문제 목록
        """
        issues = []
        
        # 중증도와 치료 정보 일관성
        severity = result.get('severity_text')
        treatment = result.get('treatment', {})
        
        if severity == 'severe' and not treatment.get('er_visit') and not treatment.get('hospitalization'):
            issues.append("중증도가 severe인데 응급실 방문이나 입원 정보가 없습니다")
        
        if treatment.get('er_visit') and severity == 'mild':
            issues.append("응급실 방문이 있는데 중증도가 mild입니다")
        
        # 아나필락시스와 중증도 일관성
        symptoms = result.get('symptoms', {})
        anaphylaxis_symptoms = symptoms.get('anaphylaxis', [])
        if anaphylaxis_symptoms and severity != 'severe':
            issues.append("아나필락시스 증상이 있는데 중증도가 severe가 아닙니다")
        
        # 시간과 증상 일관성
        onset_time = result.get('onset_time_minutes')
        if onset_time == 0 and '즉시' not in original_text.lower() and '직후' not in original_text.lower():
            issues.append("시간이 0분인데 즉시/직후 표현이 없습니다")
        
        return issues
    
    def _generate_suggestions(self, result: Dict[str, Any], 
                             original_text: str) -> List[str]:
        """
        개선 제안 생성
        
        Args:
            result: 추출 결과
            original_text: 원본 텍스트
            
        Returns:
            개선 제안 목록
        """
        suggestions = []
        
        # 약물명 개선 제안
        if not result.get('culprit_drug', {}).get('name'):
            suggestions.append("원본 텍스트에서 약물명을 더 자세히 분석해보세요")
        
        # 증상 개선 제안
        symptoms = result.get('symptoms', {})
        total_symptoms = sum(len(symptom_list) for symptom_list in symptoms.values())
        if total_symptoms == 0:
            suggestions.append("원본 텍스트에서 증상 관련 키워드를 다시 확인해보세요")
        
        # 시간 정보 개선 제안
        if not result.get('onset_time_text') and not result.get('onset_time_minutes'):
            suggestions.append("시간 관련 표현을 더 세밀하게 분석해보세요")
        
        # 중증도 개선 제안
        if not result.get('severity_text'):
            suggestions.append("중증도 관련 키워드를 찾아보세요")
        
        return suggestions
    
    def cross_validate_with_simple(self, llm_result: Dict[str, Any], 
                                  simple_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        LLM 결과와 Simple 결과 간 교차 검증
        
        Args:
            llm_result: LLM 추출 결과
            simple_result: Simple 추출 결과
            
        Returns:
            교차 검증 결과
        """
        validation = {
            'agreement_score': 0.0,
            'disagreements': [],
            'recommendations': []
        }
        
        # 약물명 일치도
        llm_drug = llm_result.get('culprit_drug', {}).get('name', '').lower()
        simple_drug = simple_result.get('culprit_drug', {}).get('name', '').lower()
        
        if llm_drug and simple_drug:
            if llm_drug == simple_drug:
                validation['agreement_score'] += 0.3
            else:
                validation['disagreements'].append(f"약물명 불일치: LLM='{llm_drug}', Simple='{simple_drug}'")
        
        # 증상 일치도
        llm_symptoms = set()
        simple_symptoms = set()
        
        for system_symptoms in llm_result.get('symptoms', {}).values():
            llm_symptoms.update(s.lower() for s in system_symptoms)
        
        for system_symptoms in simple_result.get('symptoms', {}).values():
            simple_symptoms.update(s.lower() for s in system_symptoms)
        
        if llm_symptoms and simple_symptoms:
            intersection = llm_symptoms.intersection(simple_symptoms)
            union = llm_symptoms.union(simple_symptoms)
            symptom_agreement = len(intersection) / len(union) if union else 0
            validation['agreement_score'] += symptom_agreement * 0.4
            
            if symptom_agreement < 0.5:
                validation['disagreements'].append(f"증상 일치도 낮음: {symptom_agreement:.2f}")
        
        # 중증도 일치도
        llm_severity = llm_result.get('severity_text', '').lower()
        simple_severity = simple_result.get('severity_text', '').lower()
        
        if llm_severity and simple_severity:
            if llm_severity == simple_severity:
                validation['agreement_score'] += 0.3
            else:
                validation['disagreements'].append(f"중증도 불일치: LLM='{llm_severity}', Simple='{simple_severity}'")
        
        # 권장사항
        if validation['agreement_score'] < 0.5:
            validation['recommendations'].append("두 방법의 결과가 크게 다릅니다. 원본 텍스트를 다시 검토해보세요")
        elif validation['agreement_score'] > 0.8:
            validation['recommendations'].append("두 방법의 결과가 일치합니다. 높은 신뢰도를 가집니다")
        
        return validation
    
    def extract_with_multiple_models(self, event_text: str, 
                                    event_date: Optional[str],
                                    models: List[str] = None) -> Dict[str, Any]:
        """
        여러 모델로 동시 추출 및 비교
        
        Args:
            event_text: 이벤트 설명 텍스트
            event_date: 이벤트 날짜
            models: 사용할 모델 목록 (없으면 기본 모델들)
            
        Returns:
            모델별 결과 및 비교 분석
        """
        if models is None:
            models = ['gpt-4', 'gpt-3.5-turbo']
        
        results = {}
        comparison = {
            'models_used': models,
            'agreement_score': 0.0,
            'consensus_result': {},
            'disagreements': [],
            'recommendations': []
        }
        
        logger.info(f"다중 모델 추출 시작: {models}")
        
        # 각 모델로 추출
        for model in models:
            if model not in self.supported_models:
                logger.warning(f"지원하지 않는 모델: {model}")
                continue
            
            try:
                # 임시로 모델 변경
                original_model = self.model
                self.model = model
                
                result = self._extract_event_with_llm(event_text, event_date)
                if result:
                    results[model] = result
                    logger.info(f"모델 {model} 추출 완료")
                
                # 원래 모델로 복원
                self.model = original_model
                
            except Exception as e:
                logger.error(f"모델 {model} 추출 실패: {e}")
                results[model] = None
        
        # 결과 비교 분석
        if len(results) > 1:
            comparison.update(self._compare_model_results(results))
        
        return {
            'individual_results': results,
            'comparison': comparison
        }
    
    def _compare_model_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        모델 결과 비교 분석
        
        Args:
            results: 모델별 결과
            
        Returns:
            비교 분석 결과
        """
        comparison = {
            'agreement_score': 0.0,
            'consensus_result': {},
            'disagreements': [],
            'recommendations': []
        }
        
        valid_results = {k: v for k, v in results.items() if v is not None}
        
        if len(valid_results) < 2:
            return comparison
        
        # 약물명 일치도
        drug_names = {}
        for model, result in valid_results.items():
            drug_name = result.get('culprit_drug', {}).get('name', '').lower()
            if drug_name:
                drug_names[model] = drug_name
        
        if len(set(drug_names.values())) == 1:
            comparison['agreement_score'] += 0.3
            comparison['consensus_result']['culprit_drug'] = {
                'name': list(drug_names.values())[0],
                'agreement': True
            }
        else:
            comparison['disagreements'].append(f"약물명 불일치: {drug_names}")
        
        # 증상 일치도
        all_symptoms = {}
        for model, result in valid_results.items():
            symptoms = set()
            for system_symptoms in result.get('symptoms', {}).values():
                symptoms.update(s.lower() for s in system_symptoms)
            all_symptoms[model] = symptoms
        
        if all_symptoms:
            # 모든 모델의 증상 교집합
            common_symptoms = set.intersection(*all_symptoms.values())
            # 모든 모델의 증상 합집합
            all_symptoms_union = set.union(*all_symptoms.values())
            
            if all_symptoms_union:
                symptom_agreement = len(common_symptoms) / len(all_symptoms_union)
                comparison['agreement_score'] += symptom_agreement * 0.4
                
                comparison['consensus_result']['symptoms'] = {
                    'common': list(common_symptoms),
                    'agreement_rate': symptom_agreement
                }
        
        # 중증도 일치도
        severities = {}
        for model, result in valid_results.items():
            severity = result.get('severity_text', '').lower()
            if severity:
                severities[model] = severity
        
        if len(set(severities.values())) == 1:
            comparison['agreement_score'] += 0.3
            comparison['consensus_result']['severity'] = {
                'text': list(severities.values())[0],
                'agreement': True
            }
        else:
            comparison['disagreements'].append(f"중증도 불일치: {severities}")
        
        # 권장사항 생성
        if comparison['agreement_score'] > 0.8:
            comparison['recommendations'].append("모든 모델의 결과가 높은 일치도를 보입니다")
        elif comparison['agreement_score'] < 0.5:
            comparison['recommendations'].append("모델 간 결과 차이가 큽니다. 원본 텍스트를 재검토하세요")
        
        return comparison
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        지원하는 모델 정보 반환
        
        Returns:
            모델 정보 딕셔너리
        """
        return {
            'current_model': self.model,
            'supported_models': self.supported_models,
            'model_capabilities': {
                'max_tokens': self.supported_models.get(self.model, {}).get('max_tokens', 4096),
                'cost_per_1k': self.supported_models.get(self.model, {}).get('cost_per_1k', 0.002)
            }
        }
    
    def switch_model(self, model: str) -> bool:
        """
        모델 전환
        
        Args:
            model: 전환할 모델명
            
        Returns:
            전환 성공 여부
        """
        if model not in self.supported_models:
            logger.error(f"지원하지 않는 모델: {model}")
            return False
        
        old_model = self.model
        self.model = model
        
        # 모델별 최적 설정 적용
        model_info = self.supported_models[model]
        if model_info['max_tokens'] < self.max_tokens:
            self.max_tokens = model_info['max_tokens']
        
        logger.info(f"모델 전환: {old_model} -> {model}")
        return True
    
    def _process_batch_chunk_with_api_key(self, batch: List[AllergyIntolerance], 
                                          api_key_index: int) -> tuple[Dict[str, List[ADE]], Dict[str, List[ChallengeTest]]]:
        """
        특정 API 키를 사용하여 배치 청크 처리
        
        Args:
            batch: AllergyIntolerance 배치
            api_key_index: 사용할 API 키 인덱스
            
        Returns:
            ADE 및 Challenge Test 결과
        """
        ade_results = {}
        challenge_test_results = {}
        
        # 해당 인덱스의 API 키로 클라이언트 생성
        if self.api_keys and api_key_index < len(self.api_keys):
            try:
                # 임시로 API 키 변경
                original_client = self.client
                self.client = OpenAI(api_key=self.api_keys[api_key_index])
                logger.debug(f"API 키 인덱스 {api_key_index} 사용")
                
                # 배치 처리
                for allergy in batch:
                    try:
                        ade_list, challenge_test_list = self.process_allergy(allergy)
                        ade_results[allergy.id] = ade_list
                        challenge_test_results[allergy.id] = challenge_test_list
                    except Exception as e:
                        logger.error(f"배치 처리 중 에러 {allergy.id}: {e}")
                        ade_results[allergy.id] = []
                        challenge_test_results[allergy.id] = []
                
                # 원래 클라이언트 복원
                self.client = original_client
                
            except Exception as e:
                logger.error(f"API 키 인덱스 {api_key_index} 사용 중 에러: {e}")
                # 기본 처리로 폴백
                return self._process_batch_chunk(batch)
        else:
            # 기본 처리
            return self._process_batch_chunk(batch)
        
        return ade_results, challenge_test_results
    
    def get_token_usage_report(self) -> Dict[str, Any]:
        """토큰 사용량 보고서 반환"""
        # 예상 비용 계산
        model_info = self.supported_models.get(self.model, {})
        cost_per_1k = model_info.get('cost_per_1k', 0)
        estimated_cost = (self.token_usage.get('total_tokens', 0) / 1000) * cost_per_1k
        
        return {
            'model': self.model,
            'api_key_count': len(self.api_keys) if self.api_keys else 1,
            'token_usage': self.token_usage,
            'estimated_cost': estimated_cost,
            'cost_per_1k': cost_per_1k,
            'cache_stats': {
                'hits': self._cache_hits,
                'misses': self._cache_misses,
                'size': len(self._cache)
            },
            'error_stats': self.error_stats
        }
    
    def estimate_cost(self, text_length: int, model: str = None) -> Dict[str, Any]:
        """
        처리 비용 추정
        
        Args:
            text_length: 텍스트 길이
            model: 모델명 (없으면 현재 모델)
            
        Returns:
            비용 추정 정보
        """
        model = model or self.model
        model_info = self.supported_models.get(model, {})
        
        if not model_info:
            return {'error': f'지원하지 않는 모델: {model}'}
        
        # 토큰 수 추정 (대략적으로 1토큰 = 4글자)
        estimated_tokens = text_length // 4
        
        # 입력/출력 토큰 비용 계산
        input_cost = (estimated_tokens / 1000) * model_info['cost_per_1k']
        output_cost = (self.max_tokens / 1000) * model_info['cost_per_1k']
        
        total_cost = input_cost + output_cost
        
        return {
            'model': model,
            'estimated_tokens': estimated_tokens,
            'max_output_tokens': self.max_tokens,
            'input_cost': input_cost,
            'output_cost': output_cost,
            'total_cost': total_cost,
            'cost_per_1k': model_info['cost_per_1k']
        }
    
    def _split_challenge_test_text(self, description: str) -> (str, Optional[str]):
        """
        주어진 텍스트에서 ADE 이벤트 부분과 Challenge Test 부분을 분리합니다.
        
        Args:
            description: 전체 설명 텍스트
            
        Returns:
            (ADE 이벤트 텍스트, Challenge Test 텍스트 또는 None)
        """
        challenge_test_markers = [
            '약물알레르기 확진검사', '유발검사', 'provocation test',
            'challenge test', 'skin prick test', 'spt', 'intradermal test', 'idt'
        ]
        
        # 소문자로 변환하여 검색
        lower_description = description.lower()
        
        # 마커 위치 찾기
        split_pos = -1
        for marker in challenge_test_markers:
            pos = lower_description.find(marker)
            if pos != -1:
                if split_pos == -1 or pos < split_pos:
                    split_pos = pos
                    
        if split_pos != -1:
            # 마커가 포함된 줄의 시작부터 분리
            line_start_pos = description.rfind('\n', 0, split_pos) + 1
            
            ade_text = description[:line_start_pos].strip()
            challenge_text = description[line_start_pos:].strip()
            
            # ADE 텍스트 끝에 마커가 포함된 경우, 해당 줄 제거
            if any(marker in ade_text.lower().splitlines()[-1] for marker in challenge_test_markers):
                lines = ade_text.splitlines()
                ade_text = "\n".join(lines[:-1]).strip()

            return ade_text, challenge_text
        
        return description, None
