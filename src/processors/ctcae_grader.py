"""
CTCAE (Common Terminology Criteria for Adverse Events) Grading 시스템
증상의 중증도를 평가하는 모듈
"""

from typing import List, Dict, Optional, Tuple
from loguru import logger

from ..models import CTCAEGradeEnum, Symptoms, SystemSymptom
from ..config import SYSTEM_SYMPTOMS


class CTCAEGrader:
    """CTCAE 등급 평가 클래스"""
    
    # CTCAE 등급별 키워드 (심각도 순)
    GRADE_KEYWORDS = {
        CTCAEGradeEnum.GRADE_5: [
            "사망", "death", "fatal", "died"
        ],
        CTCAEGradeEnum.GRADE_4: [
            "생명위협", "life-threatening", "중환자실", "icu", "심폐소생술",
            "cpr", "기계호흡", "mechanical ventilation", "투석", "dialysis",
            "의식소실", "unconscious", "혼수", "coma", "쇼크", "shock"
        ],
        CTCAEGradeEnum.GRADE_3: [
            "입원", "admission", "hospitalization", "중증", "severe",
            "응급실", "emergency", "er visit", "수술", "surgery",
            "수혈", "transfusion", "정맥주사", "iv", "산소치료", "oxygen"
        ],
        CTCAEGradeEnum.GRADE_2: [
            "중등도", "moderate", "약물치료", "medication", "처방",
            "prescription", "외래", "outpatient", "일상생활제한",
            "limitation", "불편", "discomfort"
        ],
        CTCAEGradeEnum.GRADE_1: [
            "경증", "mild", "경미", "minor", "약간", "slight",
            "일시적", "temporary", "자연회복", "self-limited"
        ]
    }
    
    def __init__(self):
        """CTCAE Grader 초기화"""
        self.system_symptoms = SYSTEM_SYMPTOMS
    
    def classify_symptoms_by_system(self, symptoms_text: str) -> Dict[str, List[str]]:
        """
        증상 텍스트를 시스템별로 분류
        
        Args:
            symptoms_text: 증상 설명 텍스트
            
        Returns:
            시스템별 증상 딕셔너리
        """
        classified = {
            "피부": [],
            "호흡기계": [],
            "소화기계": [],
            "심혈관계": [],
            "신경계": [],
            "아나필락시스": [],
            "기타": []
        }
        
        if not symptoms_text:
            return classified
        
        symptoms_lower = symptoms_text.lower()
        identified_symptoms = set()
        
        # 각 시스템별 키워드 매칭
        for system, keywords in self.system_symptoms.items():
            for keyword in keywords:
                if keyword.lower() in symptoms_lower:
                    if keyword not in identified_symptoms:
                        classified[system].append(keyword)
                        identified_symptoms.add(keyword)
        
        # 분류되지 않은 증상은 기타로
        # 간단한 휴리스틱: 일반적인 증상 패턴 찾기
        unclassified_patterns = [
            "발열", "fever", "피로", "fatigue", "무력감", "weakness",
            "통증", "pain", "부종", "swelling", "출혈", "bleeding"
        ]
        
        for pattern in unclassified_patterns:
            if pattern in symptoms_lower and pattern not in identified_symptoms:
                classified["기타"].append(pattern)
        
        return classified
    
    def grade_symptom_severity(self, symptom_text: str) -> CTCAEGradeEnum:
        """
        증상 텍스트에서 CTCAE 등급 추정
        
        Args:
            symptom_text: 증상 설명 텍스트
            
        Returns:
            CTCAE 등급
        """
        if not symptom_text:
            return CTCAEGradeEnum.NOT_EVALUATED
        
        symptom_lower = symptom_text.lower()
        
        # 등급별 키워드 매칭 (높은 등급부터)
        for grade, keywords in self.GRADE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in symptom_lower:
                    return grade
        
        # 키워드가 없으면 기본 등급 1
        return CTCAEGradeEnum.GRADE_1
    
    def grade_system_symptoms(self, symptoms: Dict[str, List[str]], 
                            description: str = "") -> Symptoms:
        """
        시스템별 증상에 CTCAE 등급 부여
        
        Args:
            symptoms: 시스템별 증상 딕셔너리
            description: 전체 설명 텍스트 (추가 컨텍스트용)
            
        Returns:
            Symptoms 객체
        """
        result = Symptoms()
        
        for system in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "아나필락시스", "기타"]:
            system_symptoms = symptoms.get(system, [])
            
            if system_symptoms:
                system_obj = SystemSymptom()
                system_obj.발생여부 = True
                system_obj.구체적인_증상 = system_symptoms
                
                # 시스템별 증상의 최대 등급 계산
                max_grade = CTCAEGradeEnum.GRADE_1
                for symptom in system_symptoms:
                    # 설명 텍스트에서 해당 증상 주변 컨텍스트 추출
                    context = self._extract_symptom_context(symptom, description)
                    grade = self.grade_symptom_severity(context)
                    if self._compare_grades(grade, max_grade) > 0:
                        max_grade = grade
                
                system_obj.CTCAE_grade = max_grade
                
                # 결과에 설정
                setattr(result, system, system_obj)
        
        return result
    
    def calculate_overall_grade(self, symptoms: Symptoms) -> CTCAEGradeEnum:
        """
        전체 CTCAE 등급 계산 (최고 등급)
        
        Args:
            symptoms: Symptoms 객체
            
        Returns:
            전체 CTCAE 등급
        """
        max_grade = CTCAEGradeEnum.NOT_EVALUATED
        
        for system in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "아나필락시스", "기타"]:
            system_obj = getattr(symptoms, system)
            if system_obj.발생여부 and system_obj.CTCAE_grade:
                if self._compare_grades(system_obj.CTCAE_grade, max_grade) > 0:
                    max_grade = system_obj.CTCAE_grade
        
        return max_grade
    
    def grade_from_severity_text(self, severity: Optional[str]) -> CTCAEGradeEnum:
        """
        FHIR severity 텍스트를 CTCAE 등급으로 변환
        
        Args:
            severity: FHIR severity (mild, moderate, severe)
            
        Returns:
            CTCAE 등급
        """
        if not severity:
            return CTCAEGradeEnum.NOT_EVALUATED
        
        severity_lower = severity.lower()
        
        if "mild" in severity_lower:
            return CTCAEGradeEnum.GRADE_1
        elif "moderate" in severity_lower:
            return CTCAEGradeEnum.GRADE_2
        elif "severe" in severity_lower:
            return CTCAEGradeEnum.GRADE_3
        else:
            return CTCAEGradeEnum.NOT_EVALUATED
    
    def _extract_symptom_context(self, symptom: str, full_text: str, 
                                context_chars: int = 100) -> str:
        """
        증상 주변의 컨텍스트 추출
        
        Args:
            symptom: 증상 키워드
            full_text: 전체 텍스트
            context_chars: 추출할 컨텍스트 문자 수
            
        Returns:
            증상 주변 컨텍스트
        """
        if not full_text:
            return symptom
        
        symptom_lower = symptom.lower()
        text_lower = full_text.lower()
        
        pos = text_lower.find(symptom_lower)
        if pos == -1:
            return symptom
        
        start = max(0, pos - context_chars)
        end = min(len(full_text), pos + len(symptom) + context_chars)
        
        return full_text[start:end]
    
    def _compare_grades(self, grade1: CTCAEGradeEnum, 
                       grade2: CTCAEGradeEnum) -> int:
        """
        두 CTCAE 등급 비교
        
        Args:
            grade1: 첫 번째 등급
            grade2: 두 번째 등급
            
        Returns:
            grade1이 높으면 양수, 같으면 0, 낮으면 음수
        """
        grade_order = {
            CTCAEGradeEnum.NOT_EVALUATED: 0,
            CTCAEGradeEnum.GRADE_0: 1,
            CTCAEGradeEnum.GRADE_1: 2,
            CTCAEGradeEnum.GRADE_2: 3,
            CTCAEGradeEnum.GRADE_3: 4,
            CTCAEGradeEnum.GRADE_4: 5,
            CTCAEGradeEnum.GRADE_5: 6
        }
        
        return grade_order.get(grade1, 0) - grade_order.get(grade2, 0)
    
    def apply_specific_rules(self, symptoms: Symptoms, description: str) -> Symptoms:
        """
        특정 규칙 적용 (rule_for_ctcae_grading.mdc 기반)
        
        Args:
            symptoms: 기본 평가된 Symptoms 객체
            description: 전체 설명 텍스트
            
        Returns:
            규칙 적용 후 Symptoms 객체
        """
        desc_lower = description.lower() if description else ""
        
        # 피부계 특별 규칙
        if symptoms.피부.발생여부:
            if any(keyword in desc_lower for keyword in 
                  ["스티븐스존슨", "stevens-johnson", "ten", "독성표피괴사"]):
                symptoms.피부.CTCAE_grade = CTCAEGradeEnum.GRADE_4
            elif "전신" in desc_lower and "발진" in desc_lower:
                if symptoms.피부.CTCAE_grade == CTCAEGradeEnum.GRADE_1:
                    symptoms.피부.CTCAE_grade = CTCAEGradeEnum.GRADE_2
        
        # 호흡기계 특별 규칙
        if symptoms.호흡기계.발생여부:
            if any(keyword in desc_lower for keyword in 
                  ["기관삽관", "intubation", "기계호흡", "ventilator"]):
                symptoms.호흡기계.CTCAE_grade = CTCAEGradeEnum.GRADE_4
            elif "산소" in desc_lower:
                if symptoms.호흡기계.CTCAE_grade == CTCAEGradeEnum.GRADE_1:
                    symptoms.호흡기계.CTCAE_grade = CTCAEGradeEnum.GRADE_3
        
        # 심혈관계 특별 규칙
        if symptoms.심혈관계.발생여부:
            if any(keyword in desc_lower for keyword in 
                  ["심정지", "cardiac arrest", "제세동", "defibrillation"]):
                symptoms.심혈관계.CTCAE_grade = CTCAEGradeEnum.GRADE_4
            elif "승압제" in desc_lower or "vasopressor" in desc_lower:
                if symptoms.심혈관계.CTCAE_grade in [CTCAEGradeEnum.GRADE_1, CTCAEGradeEnum.GRADE_2]:
                    symptoms.심혈관계.CTCAE_grade = CTCAEGradeEnum.GRADE_3
        
        return symptoms
