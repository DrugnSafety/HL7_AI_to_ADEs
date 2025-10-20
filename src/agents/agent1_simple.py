"""
Agent1: 간단한 Description 분석 (API 키 없이 테스트용)
고도화된 증상 키워드 사전과 보조 데이터 구조 적용
"""

import re
from typing import List, Dict, Optional, Any, Set
from datetime import datetime
from loguru import logger

from ..models import (
    ADE, CulpritDrug, Symptoms, SystemSymptom, 
    DrugTreatment, CTCAEGradeEnum, AllergyIntolerance,
    ChallengeTest, ChallengeTestProtocol
)
from ..processors.ctcae_grader import CTCAEGrader
from ..processors.drug_classifier import DrugClassifier


# ============================================================
# 고도화된 증상 키워드 사전
# ============================================================

SYMPTOM_KEYWORDS = {
    'skin': [
        # CSV 기반 공식 용어
        'Acute urticaria', 'Angioedema', 'Conjunctival edema', 'Conjunctival oedema', 
        'Eruption', 'Eruption fixed', 'Erythema', 'Erythematous eruption',
        'Erythematous skin rash', 'Eye edema', 'Eye oedema', 'Eye red', 
        'Face edema', 'Face oedema', 'Fixed drug eruption', 'Fixed eruption',
        'Generalised eruption', 'Generalised itching', 'Generalised oedema', 
        'Generalised rash', 'Generalized itching', 'Generalized rash', 
        'Generalized urticaria', 'Itching', 'Itchy rash', 'Ocular hyperaemia', 
        'Oedema mucosal', 'Pruritis', 'Pruritus', 'Rash', 'Rash erythematous', 
        'Rash pruritic', 'Redness', 'Skin discoloration', 'Skin discolouration', 
        'Urticaria', 'Urticaria generalised',
        '가려운 발진', '가려움', '결막 부종', '고정 발진', '고정 약물 발진', 
        '급성 두드러기', '눈 부종', '눈 충혈', '두드러기', '발적', '발진',
        '소양성 발진', '소양증', '안 충혈', '안면 부종', '전신 가려움', 
        '전신 두드러기', '전신 발진', '전신 부종', '점막 부종', '피부 변색', 
        '혈관 부종', '홍반', '홍반성 발진', '홍반성 피부 발진',
        
        # 추가 일상 표현 및 동의어
        'hives', 'swelling', 'edema', '붓기', '부종', '얼굴붓기', '입술붓기', 
        '혀붓기', '목붓기', '눈붓기', '피부발진', '붉어짐', '빨개짐',
        '좁쌀', '물집', 'blister', 'vesicle', '수포', '농포', 'pustule',
        '가려워', '긁고싶다', '긁음', '소양감', 'itchiness',
        '따끔거림', 'tingling', '찌릿', '작열감', 'burning',
        '창백', 'pallor', 'pale', '파래짐', '청색증', 'cyanosis',
        '달아오름', '홍조', 'flushing', '벗겨짐', 'desquamation', 'peeling',
        '건조', 'dryness', '각질', 'scaling', '반점', 'macule', 'macular',
        '구진', 'papule', '반상출혈', 'petechiae', '점상출혈',
        '궤양', 'ulcer', '헐음', '짓무름', '피부병변', 'skin lesion'
    ],
    
    'respiratory': [
        # CSV 기반 공식 용어
        'Cough', 'Edema larynx', 'Laryngeal oedema', 'Laryngeal pain', 
        'Musculoskeletal discomfort', 'Nasal congestion', 'Neck discomfort', 
        'Oxygen saturation decreased', 'Pharyngolaryngeal symptom', 
        'Pharyngolarynx foreign body feeling', 'Rhinorrhea', 'Rhinorrhoea', 
        'Sensation of foreign body', 'Sneezing', 'Wheezing',
        '근골격 불편감', '기침', '목 불편감', '산소 포화도 감소', '이물감', 
        '인후두 이물감', '인후두 증상', '재채기', '천명', '코 막힘', 
        '코가 막힘', '콧물', '후두 부종', '후두 통증',
        
        # 추가 일상 표현 및 동의어
        '호흡곤란', 'dyspnea', 'dyspnoea', 'shortness of breath', 'SOB',
        '숨참', '숨가쁨', '숨쉬기힘듦', '숨이차다', '숨못쉬겠다',
        '호흡장애', 'respiratory distress', '과호흡', 'hyperventilation',
        '빈호흡', 'tachypnea', '질식감', 'suffocation', 'choking', '숨막힘',
        '쌕쌕', '쌕쌕거림', '그르렁', 'rattling', '천식', 'asthma',
        '협착음', 'stridor', '기해', '마른기침', 'dry cough', '가래', 
        'sputum', 'phlegm', '기침나다',
        '목조임', '목이조이다', '목이막히다', 'throat tightness',
        '연하곤란', 'dysphagia', '삼키기힘듦', '삼킬수없다',
        '쉰목소리', 'hoarseness', '목소리변화', 'voice change',
        '인두부종', 'pharyngeal edema', '인후부종', '인후통', 'sore throat',
        '기도폐쇄', 'airway obstruction', '기도협착',
        '흉부압박감', 'chest tightness', '가슴답답함', '가슴답답',
        'chest discomfort', '흉통', 'chest pain', '가슴조임',
        '콧물나다', '코막혀', '코답답', '재채기나다', '하악', '에취'
    ],
    
    'gastrointestinal': [
        # CSV 기반 공식 용어 (간 기능 포함)
        'ALT flare up', 'ALT 급격 상승', 'Abdominal pain', 
        'Alanine aminotransferase increased', 'Elevated liver enzyme levels', 
        'Hepatic enzyme increased', 'Lip edema', 'Lip oedema', 'Lip swelling', 
        'Nausea', 'Vomiting',
        '간 효소 수치 상승', '간 효소 증가', '구토', '복통', 
        '알라닌 아미노 전이 효소 증가', '오심', '입술 부종', '입술 종창',
        
        # 추가 일상 표현 및 동의어
        '구역', '메스꺼움', '매스껍고', '울렁거림', 'queasiness',
        '토할것같다', '토함', '토하다', '게워냄', '속쓰림', 'heartburn',
        '배아픔', '배아프다', '복부경련', '배경련', 'abdominal cramp',
        '복부불편감', 'abdominal discomfort', '상복부통증', 'epigastric pain',
        '하복부통증', 'lower abdominal pain', '복부팽만', 'abdominal distension',
        '배부품', '배가부르다', '설사', 'diarrhea', '묽은변', '무른변',
        '복명음', 'borborygmi', '꾸르륵', '배에서소리',
        '장음항진', 'hyperactive bowel sound',
        '연하곤란', 'dysphagia', '삼키기어려움',
        '식욕부진', 'anorexia', '입맛없음', '못먹겠다',
        '변비', 'constipation', '실금', 'incontinence',
        '입술붓기', '입술부음', '입술통증'
    ],
    
    'cardiovascular': [
        # CSV 기반 공식 용어
        'Acute chest pain', 'Blood pressure decreased', 'Blood pressure low', 
        'Blood pressure systolic decreased', 'Chest discomfort', 'Chest pain', 
        'Chest strangled feeling of', 'Dizziness', 'Dyspnea', 'Dyspnoea', 
        'Hypotension', 'Hypotensive', 'Leukocytopenia', 'Leukopenia', 
        'Low blood pressure', 'Tachycardia', 'Tightness in chest',
        '급성 흉통', '백혈구 감소증', '빈맥', '수축기 혈압 감소', '어지러움', 
        '저혈압', '혈압 감소', '호흡 곤란', '흉부 답답함', '흉부 불편감', 
        '흉부 조임감', '흉통',
        
        # 추가 일상 표현 및 동의어
        '혈압저하', '혈압떨어짐', '혈압낮음', '쇼크', 'shock',
        '기립성저혈압', 'orthostatic hypotension',
        '고혈압', 'hypertension', '혈압상승', '혈압높음',
        '맥박빠름', '심박수증가', '심장빨리뛴다', '심장두근거림',
        '서맥', 'bradycardia', '맥박느림', '맥박늦음',
        '부정맥', 'arrhythmia', '맥불규칙', '심장불규칙',
        '심계항진', 'palpitation', '두근거림', '두근두근',
        '가슴두근거림', '맥박미약', 'weak pulse', '맥박약함',
        '맥박불규칙', 'irregular pulse',
        '가슴통증', '가슴아픔', '흉부통증', '흉부압박감', 'chest pressure',
        '가슴눌림', '가슴조임', '심정지', 'cardiac arrest',
        '심근허혈', 'myocardial ischemia', '심근경색', 'myocardial infarction',
        '말초순환장애', 'peripheral circulation disorder',
        '손발차가움', 'cold extremities', '창백', 'pallor', '파랗게질림',
        '청색증', 'cyanosis', '어지럽다', '현기증', 'vertigo',
        '핑도는느낌', '빙빙돈다'
    ],
    
    'nervous': [
        # CSV 기반 공식 용어
        'Consciousness decreased', 'Consciousness loss', 
        'Depressed level of consciousness', 'Dysphonia', 'Headache', 
        'Loss of consciousness', 'Paraesthesia', 'Pharyngeal paraesthesia', 
        'Sleepy', 'Somnolence', 'Tingling feet/hands', 'Tingling throat', 
        'Tremor', 'Tremor of hands', 'Voice alteration',
        '두통', '발/손 저림', '발성 장애', '손 떨림', '음성 변화', 
        '의식 소실', '의식 저하', '의식 저하 수준', '인두 지각 이상', 
        '인후 따끔거림', '졸림', '지각 이상', '진전',
        
        # 추가 일상 표현 및 동의어
        'LOC', '의식잃음', '실신', 'syncope', '기절', '졸도', 'fainting',
        '쓰러짐', 'collapse', '까무러침', '정신잃음',
        '의식변화', 'altered consciousness', '의식혼탁', 'confusion', '혼란',
        '기면', 'drowsiness', '혼수', 'coma',
        '어지럼증', 'dizziness', '어지러움', '현훈', 'vertigo', '빙빙도는',
        '어질어질', '비틀거림', 'staggering', '균형장애', 'imbalance',
        '머리아픔', '두부불편감', 'head discomfort', '머리무겁다',
        '이상감각', 'paresthesia', '저림', '찌릿', '무감각', 'numbness',
        '감각둔화', 'hypoesthesia', '따끔거림', 'tingling', '얼얼함',
        '손저림', '발저림', '손발저림',
        '근력약화', 'weakness', '힘빠짐', '힘없음', '마비', 'paralysis',
        '떨림', 'tremor', '경련', 'convulsion', 'seizure', '발작',
        '몸떨림', '손떨림',
        '불안', 'anxiety', '초조', '안절부절', 'restlessness', 'agitation',
        '혼돈', 'disorientation', '공포감', 'sense of impending doom',
        '목소리쉼', '목소리이상', '말못함', '발음곤란'
    ],
    
    'anaphylaxis': [
        # CSV 기반 공식 용어
        'Anaphylactic reaction', 'Anaphylaxis', 
        '아나필락시스', '아나필락시스 반응',
        
        # 추가 표현
        '아나필락시', '아나필락틱', 'anaphylactic shock',
        '아나필락시스쇼크', '과민반응', 'hypersensitivity reaction',
        '급성전신반응', '생명위협반응'
    ],
    
    'anaphylaxis': [
        # 아나필락시스 및 전신성 알레르기 반응
        'anaphylaxis', 'anaphylactic reaction', 'anaphylactic shock',
        '아나필락시스', '아나필락틱 쇼크', '아나필락시스 쇼크',
        '아나필락시양반응', 'anaphylactoid reaction',
        '중증알레르기반응', '전신알레르기반응', '전신성 과민반응',
        'systemic allergic reaction', 'systemic hypersensitivity',
        '다장기 침범', 'multi-organ involvement',
        '전신 알레르기', '전신성 반응', '급성 과민반응',
        'immediate hypersensitivity', '즉시형 과민반응',
        '생명위협반응', 'life-threatening reaction',
        '심각한 알레르기 반응', 'severe allergic reaction'
    ],
    
    'other': [
        # CSV 기반 공식 용어
        'Asthenia', 'Blood eosinophils increased', 'Burning sensation', 
        'Chills', 'Cold sweat', 'Eosinophil count increased', 'Hyperhidrosis', 
        'Myalgia', 'Pyrexia', 'Shivering', 'Sweating', 'Weakness generalised', 
        'White blood cell count decreased', 'White blood cell decreased',
        '근육통', '다한증', '떨림', '무력증', '발열', '발한', '백혈구 감소', 
        '백혈구 수 감소', '식은땀', '오한', '작열감', '전신 쇠약', 
        '혈액 호산구 증가', '호산구 수 증가',
        
        # 추가 일상 표현 및 동의어
        '전신쇠약', 'general weakness', '기운없음', '기력없음',
        '권태감', 'malaise', '무기력', '피로', 'fatigue', '피곤', '지침',
        '열', 'fever', '발열감', '열나다', '열감', '몸이뜨겁다',
        '오싹', '떨린다', '몸떨림', '냉감', '한기',
        '땀', '땀남', '땀흘림', '식은땀남', '진땀', '땀많이남',
        '전신통증', 'generalized pain', '몸살', '온몸아픔',
        '근육통', '근육아픔', '관절통', 'arthralgia', '관절아픔',
        '불편감', 'discomfort', '이상감', 'unusual feeling',
        '몸이이상하다', '뭔가이상하다', '컨디션나쁨', '몸상태안좋음',
        '통증', 'pain', '아픔', '쓰림', '화끈거림', 'burning',
        '열감', 'hot feeling', '후끈거림',
        '백혈구감소', '백혈구저하', 'leukocytopenia', 'leukopenia',
        '호산구증가', 'eosinophilia', '호산구증가증'
    ]
}


# ============================================================
# 보조 데이터 구조
# ============================================================

# 동의어 그룹 (증상 표준화용)
SYNONYM_GROUPS = {
    '아나필락시스': [
        'Anaphylaxis', 'Anaphylactic reaction', '아나필락시스', 
        '아나필락시스 반응', '아나필락시', 'anaphylactic shock'
    ],
    '호흡곤란': [
        'Dyspnea', 'Dyspnoea', '호흡 곤란', '호흡곤란', '숨참', '숨가쁨', 
        '숨쉬기힘듦', '숨이차다', 'shortness of breath', 'SOB'
    ],
    '두드러기': [
        'Urticaria', 'Hives', '두드러기', 'Generalized urticaria', 
        'Urticaria generalised', '전신 두드러기', 'Acute urticaria', '급성 두드러기'
    ],
    '혈관부종': [
        'Angioedema', '혈관 부종', '혈관부종', 'angioneurotic edema'
    ],
    '부종': [
        'Edema', 'Oedema', 'Swelling', '부종', '붓기', '부음'
    ],
    '안면부종': [
        'Face edema', 'Face oedema', 'Facial edema', '안면 부종', 
        '안면부종', '얼굴붓기', '얼굴부종'
    ],
    '가려움': [
        'Itching', 'Pruritus', 'Pruritis', '가려움', '가려워', 
        '소양증', 'Generalised itching', 'Generalized itching', '전신 가려움'
    ],
    '발진': [
        'Rash', 'Eruption', '발진', 'Generalized rash', 'Generalised rash',
        'Generalised eruption', '전신 발진', 'Erythematous rash', '홍반성 발진'
    ],
    '어지럼증': [
        'Dizziness', '어지러움', '어지럼증', 'Vertigo', '현훈', '현기증'
    ],
    '의식소실': [
        'Loss of consciousness', 'LOC', 'Consciousness loss', '의식 소실',
        '의식소실', '실신', 'Syncope', '기절', '졸도', '쓰러짐'
    ],
    '의식저하': [
        'Consciousness decreased', 'Depressed level of consciousness',
        '의식 저하', '의식저하', '의식 저하 수준', '의식혼탁'
    ],
    '구토': [
        'Vomiting', '구토', '토함', '토하다', '게워냄'
    ],
    '구역': [
        'Nausea', '구역', '오심', '메스꺼움', '매스껍고', '울렁거림'
    ],
    '저혈압': [
        'Hypotension', 'Low blood pressure', 'Blood pressure low',
        '저혈압', '혈압저하', '혈압떨어짐', 'Hypotensive'
    ],
    '빈맥': [
        'Tachycardia', '빈맥', '맥박빠름', '심박수증가'
    ],
    '흉통': [
        'Chest pain', 'Acute chest pain', '흉통', '급성 흉통',
        '가슴통증', '가슴아픔'
    ],
    '천명': [
        'Wheezing', '천명', '쌕쌕', '쌕쌕거림'
    ],
    '기침': [
        'Cough', '기침', '기해', '기침나다'
    ],
    '코막힘': [
        'Nasal congestion', '코 막힘', '코가 막힘', '코막혀', '코답답'
    ],
    '콧물': [
        'Rhinorrhea', 'Rhinorrhoea', '콧물', '콧물나다'
    ],
    '두통': [
        'Headache', '두통', '머리아픔', '두부불편감'
    ],
    '떨림': [
        'Tremor', 'Shivering', '떨림', '진전', '손떨림', 'Tremor of hands',
        '몸떨림', '오한', 'Chills'
    ],
    '발열': [
        'Pyrexia', 'Fever', '발열', '열', '열나다', '발열감'
    ],
    '근육통': [
        'Myalgia', '근육통', '근육아픔', '몸살'
    ]
}


# 중증도 판별 보조 키워드
SEVERITY_INDICATORS = {
    'grade_4_5': [
        # Grade 4-5 강력 시사 키워드
        '사망', 'death', 'expired', 'died',
        '심정지', 'cardiac arrest', '호흡정지', 'respiratory arrest',
        '심폐소생술', 'CPR', 'cardiopulmonary resuscitation',
        '삽관', 'intubation', '기관삽관', 'endotracheal intubation',
        '인공호흡기', 'ventilator', 'mechanical ventilation',
        '중환자실', 'ICU', 'intensive care unit',
        '쇼크', 'shock', '혼수', 'coma',
        '생명위협', 'life-threatening', 'life threatening'
    ],
    
    'grade_3_4': [
        # Grade 3-4 시사 키워드
        '응급', 'emergency', '응급실', 'ER', 'emergency room',
        '에피네프린', 'epinephrine', 'adrenaline', '에피펜', 'epipen',
        '입원', 'admission', 'hospitalization', 'hospitalized',
        '기도폐쇄', 'airway obstruction',
        '의식소실', 'loss of consciousness', 'LOC',
        '실신', 'syncope', '쓰러짐', 'collapse',
        '질식', 'suffocation', 'choking',
        '청색증', 'cyanosis', '파래짐',
        '경련', 'seizure', 'convulsion',
        '중증', 'severe', 'serious', '심각',
        '즉각처치', 'immediate intervention', '긴급처치',
        '스테로이드', 'steroid', 'corticosteroid',
        '항히스타민제', 'antihistamine',
        '산소투여', 'oxygen therapy', 'O2 supply'
    ],
    
    'grade_2': [
        # Grade 2 시사 키워드
        '중등도', 'moderate', '처치필요', 'treatment needed',
        '약물투여', 'medication given', 'drug administration',
        '관찰', 'observation', '모니터링', 'monitoring',
        '의학적처치', 'medical intervention',
        '투약', 'medication', '처방', 'prescription'
    ],
    
    'grade_1': [
        # Grade 1 시사 키워드
        '경미', 'mild', '약간', 'slight', '경도', 'light', 'minor',
        '자연호전', 'spontaneous resolution', '저절로호전',
        '무증상', 'asymptomatic', '증상없음',
        '경미한', '가벼운', '미미한'
    ]
}


# 시간 경과 표현 (부작용 발생 시점 추출용)
TEMPORAL_PATTERNS = {
    'immediate': [
        '즉시', '바로', 'immediately', 'right away', 'at once',
        '투여직후', '주사직후', '투약직후', '직후',
        'immediately after', 'right after administration'
    ],
    'minutes': [
        '분후', '분만에', '분경과', '분뒤',
        'minutes after', 'minutes later', 'min after', 'min later',
        '~분', 'within minutes'
    ],
    'hours': [
        '시간후', '시간만에', '시간경과', '시간뒤',
        'hours after', 'hours later', 'hr after', 'hr later',
        '~시간', 'within hours'
    ],
    'days': [
        '일후', '일만에', '일경과', '일뒤', '다음날', '익일',
        'days after', 'days later', 'day after', 'day later',
        '~일', 'next day', 'following day'
    ],
    'during': [
        '투여중', '투약중', '주사중', '투여시', '투약시',
        'during infusion', 'during administration', 'during injection',
        'while receiving', 'during treatment'
    ],
    'after': [
        '투여후', '투약후', '투여종료후', '종료후',
        'after administration', 'after infusion', 'post administration',
        'following administration', 'after completion'
    ]
}


# 부정 표현 (증상 없음을 나타내는 표현)
NEGATION_KEYWORDS = [
    '없음', '없다', '없어', '없었', '아니', '안',
    'no', 'not', 'negative', 'deny', 'denied',
    '부재', 'absent', 'absence',
    '관찰되지않음', 'not observed', 'not noted',
    '호소안함', 'no complaint', 'not complaining',
    '없다고', '아니라고', '부인', '부인함'
]


# 불확실성 표현
UNCERTAINTY_KEYWORDS = [
    '의심', 'suspected', 'suspicious', 'possibly', 'probable',
    '가능성', 'possibility', 'potential',
    '~것같다', '~듯하다', '~인듯',
    'may', 'might', 'could', 'perhaps', 'maybe',
    '확인필요', 'need to confirm', '추정', 'presumed',
    '불명확', 'unclear', 'uncertain'
]


class Agent1Simple:
    """고도화된 간단한 ADE 정보 추출 Agent (API 키 없이 테스트용)"""
    
    def __init__(self):
        """Agent1 초기화"""
        self.ctcae_grader = CTCAEGrader()
        self.drug_classifier = DrugClassifier()
        
        # 고도화된 키워드 사전 초기화
        self.symptom_keywords = SYMPTOM_KEYWORDS
        self.synonym_groups = SYNONYM_GROUPS
        self.severity_indicators = SEVERITY_INDICATORS
        self.temporal_patterns = TEMPORAL_PATTERNS
        self.negation_keywords = NEGATION_KEYWORDS
        self.uncertainty_keywords = UNCERTAINTY_KEYWORDS
        
        logger.info("Agent1 Simple 고도화 버전 초기화 완료 (API 키 불필요)")
    
    def process_allergy(self, allergy: AllergyIntolerance) -> tuple[List[ADE], List[ChallengeTest]]:
        """
        AllergyIntolerance 리소스 처리 (간단한 규칙 기반)
        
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
                # Description에서 ADE 이벤트 추출
                events = self._extract_ade_events_simple(reaction.description)
                
                for event in events:
                    # 각 이벤트를 ADE 객체로 변환
                    ade = self._create_ade_from_event_simple(event, reaction.description)
                    if ade:
                        ade_list.append(ade)
                
                # Challenge Test 추출 (규칙 기반)
                challenge_tests = self._extract_challenge_tests_simple(reaction.description)
                challenge_test_list.extend(challenge_tests)
        
        return ade_list, challenge_test_list
    
    def _extract_ade_events_simple(self, description: str) -> List[Dict[str, Any]]:
        """
        Description 텍스트에서 개별 ADE 이벤트 추출 (간단한 규칙 기반)
        
        Args:
            description: 반응 설명 텍스트
            
        Returns:
            이벤트 딕셔너리 목록
        """
        events = []
        
        # 날짜 패턴으로 이벤트 분리
        date_pattern = r'(\d{2,4}[-/.]\d{1,2}[-/.]\d{1,2})'
        date_matches = re.finditer(date_pattern, description)
        
        positions = []
        for match in date_matches:
            positions.append({
                'date': match.group(),
                'start': match.start(),
                'end': match.end()
            })
        
        # 날짜별로 텍스트 분할
        if positions:
            for i, pos in enumerate(positions):
                # 현재 날짜부터 다음 날짜까지의 텍스트
                start = pos['start']
                end = positions[i+1]['start'] if i+1 < len(positions) else len(description)
                
                event_text = description[start:end].strip()
                
                # 간단한 규칙으로 이벤트 정보 추출
                event_info = self._extract_event_simple(event_text, pos['date'])
                if event_info:
                    events.append(event_info)
        else:
            # 날짜가 없으면 전체를 하나의 이벤트로
            event_info = self._extract_event_simple(description, None)
            if event_info:
                events.append(event_info)
        
        return events
    
    def _extract_event_simple(self, event_text: str, 
                              event_date: Optional[str]) -> Optional[Dict[str, Any]]:
        """
        간단한 규칙으로 이벤트 정보 추출
        
        Args:
            event_text: 이벤트 설명 텍스트
            event_date: 이벤트 날짜
            
        Returns:
            추출된 이벤트 정보
        """
        try:
            event_info = {
                'event_text': event_text,  # 개별 이벤트 텍스트 추가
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
                    'anaphylaxis': [],  # 아나필락시스 추가
                    'other': []
                },
                'severity_text': None,
                'treatment': {'drugs': [], 'er_visit': False, 'hospitalization': False},
                'causality': None
            }
            
            # 알려진 약물명 직접 찾기 (우선순위)
            known_drugs = [
                'cefaclor', 'ceftriaxone', 'cefpodoxime', 'amoxicillin', 'ampicillin',
                'celecoxib', 'aspirin', 'naproxen', 'ketorolac', 'levofloxacin',
                'ibuprofen', 'diclofenac', 'loxoprofen', 'dexibuprofen', 'afenac',
                'gadovist', 'gadobutrol', 'gentamycin', 'ketocin', 'luckyfen', 'mosapride',
                '세파클러', '세프트리악손', '세포독심', '아목시실린', '세픽심',
                '셀레콕십', '아스피린', '나프록센', '케토롤락', '록소프로펜',
                '이부프로펜', '디클로페낙', '덱시부프로펜',
                '가도비스트', '겐타마이신'
            ]
            
            drug_found = False
            
            # 우선 알려진 약물명 검색
            for drug in known_drugs:
                if drug.lower() in event_text.lower():
                    event_info['culprit_drug']['name'] = drug
                    drug_found = True
                    break
            
            # 알려진 약물이 없으면 패턴 매칭
            if not drug_found:
                # 약물명 추출 패턴 (제외 단어 추가)
                exclude_words = ['음성', '양성', '소량', '전처치', '이후', '경구', '정맥', '피내', '피부']
                drug_patterns = [
                    r'(\w{4,})\s*(?:->|→)',  # 최소 4글자 약물명 ->
                    r'(\w{4,})\s*(?:복용|먹고|먹는)',  # 약물명 복용/먹고
                    r'(\w{4,})\s*(?:주사|맞고)',  # 약물명 주사/맞고
                    r'(\w{4,})\s*(?:투약|투여|처방)',  # 약물명 투약/투여
                    r'(\w{4,})\s*(?:포함|함유)',  # 약물 포함/함유
                ]
                
                for pattern in drug_patterns:
                    match = re.search(pattern, event_text, re.IGNORECASE)
                    if match:
                        candidate = match.group(1)
                        # 제외 단어가 아닌 경우만 약물명으로 인정
                        if candidate.lower() not in [w.lower() for w in exclude_words]:
                            event_info['culprit_drug']['name'] = candidate
                            drug_found = True
                            break
            
            # 고도화된 시간 정보 추출
            temporal_info = self._extract_temporal_info(event_text)
            event_info['onset_time_text'] = temporal_info['text']
            event_info['onset_time_minutes'] = temporal_info['minutes']
            
            # 고도화된 증상 추출 (키워드 기반) - 공백/대소문자 처리 개선
            event_text_normalized = self._normalize_text(event_text)
            
            for system, keywords in self.symptom_keywords.items():
                for keyword in keywords:
                    keyword_normalized = self._normalize_text(keyword)
                    if keyword_normalized in event_text_normalized:
                        # 동의어 그룹을 통한 표준화
                        standardized_symptom = self._standardize_symptom(keyword)
                        if standardized_symptom not in event_info['symptoms'][system]:
                            event_info['symptoms'][system].append(standardized_symptom)
            
            # 고도화된 중증도 추출
            event_info['severity_text'] = self._extract_severity(event_text)
            
            # 고도화된 치료 정보 추출
            self._extract_treatment_info(event_text, event_info)
            
            return event_info
            
        except Exception as e:
            logger.error(f"간단한 이벤트 추출 실패: {e}")
            return None
    
    def _create_ade_from_event_simple(self, event_info: Dict[str, Any], 
                                     original_description: str) -> Optional[ADE]:
        """
        이벤트 정보로부터 ADE 객체 생성 (간단한 버전)
        
        Args:
            event_info: 추출한 이벤트 정보
            original_description: 원본 설명 텍스트
            
        Returns:
            ADE 객체 또는 None
        """
        try:
            ade = ADE(agent_name="agent1")
            
            # 상세 설명 (개별 이벤트만)
            ade.description_detailed = event_info.get('event_text', '')
            
            # 원인 약물
            if event_info.get('culprit_drug') and event_info['culprit_drug'].get('name'):
                drug_info = event_info['culprit_drug']
                ade.culprit_drug = CulpritDrug(
                    drug_name=drug_info.get('name'),
                    drug_code=drug_info.get('code'),
                    drug_system=drug_info.get('system')
                )
            
            # 증상 발생일
            ade.증상_발생일 = event_info.get('event_date')
            
            # 증상 발생 시간 (분)
            ade.증상_발생시간 = event_info.get('onset_time_minutes')
            
            # 시스템별 증상 및 CTCAE grading
            if event_info.get('symptoms'):
                ade.증상 = self._process_symptoms_simple(event_info['symptoms'], original_description)
                ade.증상_CTCAE_grade = self.ctcae_grader.calculate_overall_grade(ade.증상)
            
            # 약물 치료
            if event_info.get('treatment'):
                ade.약물치료 = self._process_treatment_simple(event_info['treatment'])
            
            return ade
            
        except Exception as e:
            logger.error(f"ADE 생성 실패: {e}")
            return None
    
    def _process_symptoms_simple(self, symptoms_dict: Dict[str, List[str]], 
                                description: str) -> Symptoms:
        """
        증상 정보 처리 및 CTCAE grading (고도화된 버전)
        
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
                
                # 고도화된 CTCAE grading
                system_symptom.CTCAE_grade = self._calculate_system_grade(
                    symptom_list, description, eng_system
                )
                
                setattr(symptoms, kor_system, system_symptom)
        
        return symptoms
    
    def _calculate_system_grade(self, symptom_list: List[str], 
                               description: str, system: str) -> CTCAEGradeEnum:
        """
        시스템별 CTCAE grade 계산
        
        Args:
            symptom_list: 증상 목록
            description: 원본 설명
            system: 시스템명
            
        Returns:
            CTCAE grade
        """
        description_lower = description.lower()
        
        # 아나필락시스는 항상 Grade 4
        if system == 'anaphylaxis':
            return CTCAEGradeEnum.GRADE_4
        
        # Grade 4-5 키워드 확인
        for keyword in self.severity_indicators['grade_4_5']:
            if keyword.lower() in description_lower:
                return CTCAEGradeEnum.GRADE_4
        
        # Grade 3-4 키워드 확인
        for keyword in self.severity_indicators['grade_3_4']:
            if keyword.lower() in description_lower:
                return CTCAEGradeEnum.GRADE_3
        
        # 특정 증상별 기본 grade
        high_severity_symptoms = [
            '의식소실', 'loss of consciousness', 'LOC', '실신', 'syncope',
            '쓰러짐', 'collapse', '심정지', 'cardiac arrest',
            '호흡정지', 'respiratory arrest', '질식', 'suffocation'
        ]
        
        for symptom in symptom_list:
            if any(high_symptom.lower() in symptom.lower() 
                   for high_symptom in high_severity_symptoms):
                return CTCAEGradeEnum.GRADE_3
        
        # Grade 2 키워드 확인
        for keyword in self.severity_indicators['grade_2']:
            if keyword.lower() in description_lower:
                return CTCAEGradeEnum.GRADE_2
        
        # Grade 1 키워드 확인
        for keyword in self.severity_indicators['grade_1']:
            if keyword.lower() in description_lower:
                return CTCAEGradeEnum.GRADE_1
        
        # 기본값은 Grade 2
        return CTCAEGradeEnum.GRADE_2
    
    def _process_treatment_simple(self, treatment_info: Dict[str, Any]) -> DrugTreatment:
        """
        치료 정보 처리 (고도화된 버전)
        
        Args:
            treatment_info: 치료 정보 딕셔너리
            
        Returns:
            DrugTreatment 객체
        """
        treatment = DrugTreatment()
        
        drugs = treatment_info.get('drugs', [])
        if drugs:
            treatment.약물치료여부 = True
            # 치료 약물 표준화
            standardized_drugs = []
            for drug in drugs:
                standardized_drug = self._standardize_drug_name(drug)
                if standardized_drug not in standardized_drugs:
                    standardized_drugs.append(standardized_drug)
            treatment.치료약물 = standardized_drugs
        
        treatment.응급실_방문여부 = treatment_info.get('er_visit', False)
        
        return treatment
    
    def _standardize_drug_name(self, drug: str) -> str:
        """
        약물명 표준화
        
        Args:
            drug: 원본 약물명
            
        Returns:
            표준화된 약물명
        """
        drug_lower = drug.lower()
        
        # 치료 약물 표준화 매핑
        drug_mapping = {
            '페니라민': ['페니라민', 'pheniramine', 'pheniramine maleate', '페니', '아빌', 'avil'],
            '경구용 스테로이드': ['소론도', 'Pd', 'prednisolone', 'prednisone', 'methylprednisolone'],
            '주사용 스테로이드': ['hydrocortisone', 'methylprednisolone', 'methylPd', 'methylpd', 'dexamethasone', 'dexa'],
            '에피네프린': ['epinephrine', 'adrenaline', '에피네프린', 'adrenalin'],
            '항히스타민제': ['항히스타민제', '히스타민', '지르텍', '씨잘', '페니라민', 'pheniramine', 'peniramine', 'antihistamine', 'loratadine', 'cetirizine', 'fexofenadine', '아디팜', 'adipam', 'hydroxyzine']
        }
        
        for standard_name, variants in drug_mapping.items():
            if any(variant.lower() in drug_lower for variant in variants):
                return standard_name
        
        return drug
    
    def _extract_treatment_info(self, text: str, event_info: Dict[str, Any]) -> None:
        """
        텍스트에서 치료 정보 추출
        
        Args:
            text: 분석할 텍스트
            event_info: 이벤트 정보 딕셔너리 (수정됨)
        """
        text_lower = text.lower()
        
        # 응급실 방문 여부
        er_keywords = [
            '응급실', 'emergency', 'emergency room', 'ER', '응급실 방문',
            'emergency department', 'ED', '응급센터'
        ]
        
        for keyword in er_keywords:
            if keyword.lower() in text_lower:
                event_info['treatment']['er_visit'] = True
                break
        
        # 입원 여부
        hospitalization_keywords = [
            '입원', 'hospitalization', 'hospitalized', 'admission',
            '입원치료', '입원관찰', '입원처치'
        ]
        
        for keyword in hospitalization_keywords:
            if keyword.lower() in text_lower:
                event_info['treatment']['hospitalization'] = True
                break
        
        # 치료 약물 추출
        treatment_drugs = []
        
        # 페니라민
        if '페니라민' in text or 'pheniramine' in text_lower:
            treatment_drugs.append('페니라민')
        
        # 스테로이드
        steroid_keywords = [
            'prednisolone', 'prednisone', 'dexamethasone', 'methylprednisolone',
            'hydrocortisone', '스테로이드', 'steroid', 'corticosteroid'
        ]
        
        for keyword in steroid_keywords:
            if keyword.lower() in text_lower:
                if 'injection' in text_lower or '주사' in text or 'IV' in text:
                    treatment_drugs.append('주사용 스테로이드')
                else:
                    treatment_drugs.append('경구용 스테로이드')
                break
        
        # 에피네프린
        epinephrine_keywords = [
            'epinephrine', 'adrenaline', '에피네프린', 'adrenalin',
            'epipen', '에피펜'
        ]
        
        for keyword in epinephrine_keywords:
            if keyword.lower() in text_lower:
                treatment_drugs.append('에피네프린')
                break
        
        # 항히스타민제
        antihistamine_keywords = [
            'antihistamine', 'loratadine', 'cetirizine', 'fexofenadine',
            '항히스타민제', '항히스타민'
        ]
        
        for keyword in antihistamine_keywords:
            if keyword.lower() in text_lower:
                treatment_drugs.append('항히스타민제')
                break
        
        # 중복 제거
        event_info['treatment']['drugs'] = list(set(treatment_drugs))
    
    def process_batch(self, allergies: List[AllergyIntolerance]) -> tuple[Dict[str, List[ADE]], Dict[str, List[ChallengeTest]]]:
        """
        여러 AllergyIntolerance 배치 처리
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            리소스 ID별 ADE 목록과 Challenge Test 목록의 튜플
        """
        ade_results = {}
        challenge_test_results = {}
        
        for allergy in allergies:
            logger.info(f"Agent1 Simple 처리 중: {allergy.id}")
            ade_list, challenge_test_list = self.process_allergy(allergy)
            ade_results[allergy.id] = ade_list
            challenge_test_results[allergy.id] = challenge_test_list
            logger.info(f"Agent1 Simple 추출 완료: {len(ade_list)}개 ADE, {len(challenge_test_list)}개 Challenge Test")
        
        return ade_results, challenge_test_results
    
    def _extract_challenge_tests_simple(self, description: str) -> List[ChallengeTest]:
        """
        Description에서 약물 확진검사 정보 추출 (규칙 기반)
        
        Args:
            description: 반응 설명 텍스트
            
        Returns:
            ChallengeTest 객체 목록
        """
        challenge_tests = []
        
        # 확진검사 관련 키워드 (더 포괄적으로 확장)
        test_keywords = {
            'SPT': ['SPT', 'skin prick test', '피부단자검사', '피부반응검사', 'skin test'],
            'IDT': ['IDT', 'intradermal', '피내반응검사', '피내검사', '피내'],
            '경구유발검사': ['oral challenge', '경구유발검사', '경구 유발', 'OPT', 'oral provocation'],
            '정맥유발검사': ['IV challenge', '정맥유발검사', '정맥 유발', 'IV provocation'],
            '패치테스트': ['patch test', '패치테스트', '패치 테스트'],
            '유발검사': ['provocation test', '유발검사', 'challenge']
        }
        
        # 검사 결과 키워드 (더 자세하게)
        result_patterns = [
            (r'양성', '양성'),
            (r'positive', '양성'),
            (r'\+\+', '양성'),  # ++ 표시
            (r'\+', '양성'),    # + 표시
            (r'이상반응\+', '양성'),
            (r'음성', '음성'),
            (r'negative', '음성'),
            (r'\-', '음성'),    # - 표시
            (r'이상반응\-', '음성'),
            (r'equivocal', 'equivocal'),
            (r'애매', 'equivocal'),
            (r'불명확', 'equivocal'),
            (r':음성', '음성'),  # 콜론 뒤의 음성
            (r':\-', '음성'),    # 콜론 뒤의 -
            (r'강양성', '양성'),
        ]
        
        # 날짜 패턴 (더 유연하게)
        date_patterns = [
            r"'(\d{2})\.(\d{1,2})\.(\d{1,2})",  # '23.10.10
            r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})",  # 2023-10-10, 2023.10.10
            r"(\d{2})[-/.](\d{1,2})[-/.](\d{1,2})",  # 23-10-10
        ]
        
        # 약물명 패턴 (더 정확하게)
        drug_patterns = [
            # 날짜 이후 나오는 약물명 추출 (예: '23.10.10 ceftriaxone SPT)
            r"'\d{2}\.\d{1,2}\.\d{1,2}\s+(\w+)\s+(?:SPT|IDT|skin|피부|경구|정맥|oral|IV)",
            # 일반적인 약물 + 검사 패턴
            r'(?<![\d.])\b(\w{4,})\s+(?:SPT|IDT|skin|피부|경구|정맥|oral|IV)',  # 최소 4글자 약물명
            r'\b(\w{4,})\s+(?:유발검사|provocation|challenge)',  # 약물명 + 유발검사
            r'\b(\w{4,})\s+(?:피부반응검사|피내반응검사)',  # 약물명 + 한글 검사명
        ]
        
        # 텍스트를 문장 단위로 분리 (줄바꿈과 쉼표 기준)
        import re
        sentences = re.split(r'[\n,]', description)
        
        for sentence in sentences:
            if not sentence.strip():
                continue
            
            # 검사 키워드 확인
            test_type = None
            for test_key, keywords in test_keywords.items():
                if any(kw.lower() in sentence.lower() for kw in keywords):
                    test_type = test_key
                    break
            
            # 검사 키워드가 없으면 다음 문장으로
            if not test_type:
                # 그래도 "검사"라는 단어가 있으면 한 번 더 확인
                if '검사' in sentence or 'test' in sentence.lower():
                    test_type = '기타'
                else:
                    continue
            
            # 날짜 추출
            test_date = None
            for pattern in date_patterns:
                date_match = re.search(pattern, sentence)
                if date_match:
                    groups = date_match.groups()
                    if len(groups[0]) == 2:  # 연도가 2자리면
                        year = f"20{groups[0]}"
                    else:
                        year = groups[0]
                    month = groups[1].zfill(2)
                    day = groups[2].zfill(2)
                    test_date = f"{year}-{month}-{day}"
                    break
            
            # 약물명 추출 (여러 패턴 시도)
            drug_name = None
            for pattern in drug_patterns:
                drug_match = re.search(pattern, sentence, re.IGNORECASE)
                if drug_match:
                    drug_name = drug_match.group(1).strip()
                    # 일반적인 약물명 정리
                    drug_name = drug_name.replace('Celecoxib', 'celecoxib')
                    drug_name = drug_name.replace('Cefaclor', 'cefaclor')
                    drug_name = drug_name.replace('Ceftriaxone', 'ceftriaxone')
                    drug_name = drug_name.replace('Amoxicillin', 'amoxicillin')
                    drug_name = drug_name.replace('Aspirin', 'aspirin')
                    break
            
            # 약물명이 없으면 문장에서 알려진 약물명 찾기
            if not drug_name:
                known_drugs = [
                    'cefaclor', 'ceftriaxone', 'cefpodoxime', 'amoxicillin',
                    'celecoxib', 'aspirin', 'naproxen', 'ketorolac', 'levofloxacin',
                    '세프트리악손', '세포독심', '아목시실린', '세파클러'
                ]
                for drug in known_drugs:
                    if drug.lower() in sentence.lower():
                        drug_name = drug
                        break
            
            # 검사 결과 추출 (더 정확하게)
            test_result = None
            for pattern, result in result_patterns:
                if re.search(pattern, sentence, re.IGNORECASE):
                    test_result = result
                    break
            
            # 전처치 추출
            pretreatment = None
            if '페니라민' in sentence or 'pheniramine' in sentence.lower():
                pretreatment = '페니라민'
            elif '항히스타민' in sentence:
                pretreatment = '항히스타민제'
            
            # ChallengeTest 객체 생성 (날짜나 약물명이 있으면)
            if test_date or drug_name:
                # 프로토콜 결정
                if test_type == 'SPT':
                    method = "피부단자검사"
                    route = "피부"
                elif test_type == 'IDT':
                    method = "피내반응검사"
                    route = "피내"
                elif test_type == '경구유발검사':
                    method = "경구유발검사"
                    route = "경구"
                elif test_type == '정맥유발검사':
                    method = "정맥유발검사"
                    route = "정맥"
                elif test_type == '패치테스트':
                    method = "패치테스트"
                    route = "피부"
                else:
                    method = "확진검사"
                    route = "기타"
                
                protocol = ChallengeTestProtocol(
                    검사유형=test_type,
                    검사방법=method,
                    투여용량=None,
                    투여경로=route
                )
                
                challenge_test = ChallengeTest(
                    검사일=test_date,
                    검사장소=None,
                    검사약물=drug_name,
                    검사약물_ATC코드=self._get_atc_code(drug_name) if drug_name else None,
                    검사프로토콜=protocol,
                    검사결과=test_result,
                    결과_onset_분=None,
                    결과_증상=None,
                    전처치=pretreatment,
                    비고=sentence.strip()[:100]  # 원문 일부를 비고에 저장
                )
                
                challenge_tests.append(challenge_test)
                
                logger.debug(f"Challenge Test 추출: {drug_name} {test_type} {test_result} ({test_date})")
        
        logger.info(f"Challenge Test {len(challenge_tests)}개 추출 완료")
        return challenge_tests
    
    def _get_test_route(self, test_type: str) -> str:
        """검사 유형에 따른 투여 경로 반환"""
        route_map = {
            'SPT': '피부',
            'IDT': '피내',
            '경구유발': '경구',
            '정맥유발': '정맥',
            '패치테스트': '피부'
        }
        return route_map.get(test_type, '기타')
    
    def _get_atc_code(self, drug_name: str) -> Optional[str]:
        """약물명에 대한 ATC 코드 반환"""
        atc_codes = {
            'cefaclor': 'J01DC04',
            'ceftriaxone': 'J01DD04',
            'cefpodoxime': 'J01DD13',
            'amoxicillin': 'J01CA04',
            'levofloxacin': 'J01MA12',
            'penicillin': 'J01CE01'
        }
        
        if drug_name:
            drug_lower = drug_name.lower()
            for drug, code in atc_codes.items():
                if drug in drug_lower:
                    return code
        
        return None
    
    def _standardize_symptom(self, symptom: str) -> str:
        """
        증상을 동의어 그룹을 통해 표준화
        
        Args:
            symptom: 원본 증상명
            
        Returns:
            표준화된 증상명
        """
        for standard_name, synonyms in self.synonym_groups.items():
            if symptom.lower() in [s.lower() for s in synonyms]:
                return standard_name
        return symptom
    
    def _extract_severity(self, text: str) -> Optional[str]:
        """
        텍스트에서 중증도 추출
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            중증도 문자열 또는 None
        """
        text_lower = text.lower()
        
        # Grade 4-5 키워드 확인
        for keyword in self.severity_indicators['grade_4_5']:
            if keyword.lower() in text_lower:
                return 'severe'
        
        # Grade 3-4 키워드 확인
        for keyword in self.severity_indicators['grade_3_4']:
            if keyword.lower() in text_lower:
                return 'severe'
        
        # Grade 2 키워드 확인
        for keyword in self.severity_indicators['grade_2']:
            if keyword.lower() in text_lower:
                return 'moderate'
        
        # Grade 1 키워드 확인
        for keyword in self.severity_indicators['grade_1']:
            if keyword.lower() in text_lower:
                return 'mild'
        
        return None
    
    def _extract_temporal_info(self, text: str) -> Dict[str, Optional[Any]]:
        """
        텍스트에서 시간 정보 추출
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            시간 정보 딕셔너리
        """
        result = {'text': None, 'minutes': None}
        
        # 즉시 발생 패턴
        for pattern in self.temporal_patterns['immediate']:
            if pattern.lower() in text.lower():
                result['text'] = pattern
                result['minutes'] = 0
                return result
        
        # 분 단위 패턴
        minute_patterns = [
            r'(\d+)\s*분\s*후', r'(\d+)\s*분\s*만에', r'(\d+)\s*분\s*경과',
            r'(\d+)\s*분\s*뒤', r'(\d+)\s*min\s*after', r'(\d+)\s*min\s*later'
        ]
        
        for pattern in minute_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result['text'] = match.group(0)
                result['minutes'] = int(match.group(1))
                return result
        
        # 시간 단위 패턴
        hour_patterns = [
            r'(\d+)\s*시간\s*후', r'(\d+)\s*시간\s*만에', r'(\d+)\s*시간\s*경과',
            r'(\d+)\s*시간\s*뒤', r'(\d+)\s*hr\s*after', r'(\d+)\s*hr\s*later'
        ]
        
        for pattern in hour_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result['text'] = match.group(0)
                result['minutes'] = int(match.group(1)) * 60
                return result
        
        # 일 단위 패턴
        day_patterns = [
            r'(\d+)\s*일\s*후', r'(\d+)\s*일\s*만에', r'(\d+)\s*일\s*경과',
            r'(\d+)\s*일\s*뒤', r'(\d+)\s*day\s*after', r'(\d+)\s*day\s*later'
        ]
        
        for pattern in day_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result['text'] = match.group(0)
                result['minutes'] = int(match.group(1)) * 1440
                return result
        
        return result
    
    def _has_negation(self, text: str) -> bool:
        """
        텍스트에 부정 표현이 있는지 확인
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            부정 표현 존재 여부
        """
        text_lower = text.lower()
        for negation in self.negation_keywords:
            if negation.lower() in text_lower:
                return True
        return False
    
    def _normalize_text(self, text: str) -> str:
        """
        텍스트 정규화 (공백 제거, 소문자 변환)
        
        Args:
            text: 정규화할 텍스트
            
        Returns:
            정규화된 텍스트
        """
        # 공백 제거 및 소문자 변환
        return re.sub(r'\s+', '', text.lower())
    
    def _has_uncertainty(self, text: str) -> bool:
        """
        텍스트에 불확실성 표현이 있는지 확인
        
        Args:
            text: 분석할 텍스트
            
        Returns:
            불확실성 표현 존재 여부
        """
        text_lower = text.lower()
        for uncertainty in self.uncertainty_keywords:
            if uncertainty.lower() in text_lower:
                return True
        return False
