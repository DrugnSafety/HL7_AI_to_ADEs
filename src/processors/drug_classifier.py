"""
약물 치료 분류 모듈
치료에 사용된 약물을 분류하고 용량 정보를 추출
"""

import re
from typing import List, Dict, Optional, Tuple
from loguru import logger

from ..models import DrugTreatment
from ..config import DRUG_CLASSIFICATION


class DrugClassifier:
    """약물 분류 클래스"""
    
    def __init__(self):
        """약물 분류기 초기화"""
        self.drug_mapping = DRUG_CLASSIFICATION
        
        # 용량 패턴 정규식
        self.dose_patterns = [
            r'(\d+(?:\.\d+)?)\s*(?:mg|MG|밀리그램)',
            r'(\d+(?:\.\d+)?)\s*(?:mcg|MCG|마이크로그램)',
            r'(\d+(?:\.\d+)?)\s*(?:g|G|그램)',
            r'(\d+(?:\.\d+)?)\s*(?:ml|ML|밀리리터)',
            r'(\d+(?:\.\d+)?)\s*(?:cc|CC)',
            r'(\d+(?:\.\d+)?)\s*(?:iu|IU|단위)',
            r'(\d+(?:\.\d+)?)\s*(?:amp|AMP|앰플)',
            r'(\d+(?:\.\d+)?)\s*(?:tab|TAB|정)',
            r'(\d+(?:\.\d+)?)\s*(?:cap|CAP|캡슐)'
        ]
    
    def extract_drug_treatment(self, text: str) -> DrugTreatment:
        """
        텍스트에서 약물 치료 정보 추출
        
        Args:
            text: 치료 설명 텍스트
            
        Returns:
            DrugTreatment 객체
        """
        treatment = DrugTreatment()
        
        if not text:
            return treatment
        
        text_lower = text.lower()
        
        # 약물 치료 여부 확인
        treatment_keywords = [
            "투여", "투약", "처방", "치료", "주사", "복용",
            "administered", "given", "treated", "prescribed"
        ]
        
        if any(keyword in text_lower for keyword in treatment_keywords):
            treatment.약물치료여부 = True
        
        # 치료 약물 추출
        identified_drugs = self._classify_drugs(text)
        if identified_drugs:
            treatment.치료약물 = identified_drugs
            treatment.약물치료여부 = True
        
        # 응급실 방문 여부 확인
        er_keywords = [
            "응급실", "응급", "er", "emergency", "응급센터",
            "emergency room", "emergency department"
        ]
        
        if any(keyword in text_lower for keyword in er_keywords):
            treatment.응급실_방문여부 = True
        
        return treatment
    
    def _classify_drugs(self, text: str) -> List[str]:
        """
        텍스트에서 약물 분류 및 용량 추출
        
        Args:
            text: 약물 설명 텍스트
            
        Returns:
            분류된 약물 목록 (용량 포함)
        """
        classified_drugs = []
        text_lower = text.lower()
        
        # 각 약물 카테고리별 확인
        for category, keywords in self.drug_mapping.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    # 용량 정보 추출
                    dose = self._extract_dose_near_keyword(text, keyword)
                    
                    if dose:
                        drug_info = f"{self._format_category_name(category)} ({dose})"
                    else:
                        drug_info = self._format_category_name(category)
                    
                    if drug_info not in classified_drugs:
                        classified_drugs.append(drug_info)
                    break  # 같은 카테고리에서 중복 방지
        
        # 분류되지 않은 약물 찾기
        unclassified = self._find_unclassified_drugs(text, classified_drugs)
        classified_drugs.extend(unclassified)
        
        return classified_drugs
    
    def _extract_dose_near_keyword(self, text: str, keyword: str, 
                                  context_chars: int = 50) -> Optional[str]:
        """
        키워드 근처에서 용량 정보 추출
        
        Args:
            text: 전체 텍스트
            keyword: 약물 키워드
            context_chars: 검색할 주변 문자 수
            
        Returns:
            용량 정보 또는 None
        """
        # 키워드 위치 찾기
        keyword_lower = keyword.lower()
        text_lower = text.lower()
        
        pos = text_lower.find(keyword_lower)
        if pos == -1:
            return None
        
        # 키워드 주변 텍스트 추출
        start = max(0, pos - context_chars)
        end = min(len(text), pos + len(keyword) + context_chars)
        context = text[start:end]
        
        # 용량 패턴 매칭
        for pattern in self.dose_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                dose_value = match.group(1)
                dose_unit = match.group(0).replace(dose_value, '').strip()
                return f"{dose_value}{dose_unit}"
        
        return None
    
    def _find_unclassified_drugs(self, text: str, 
                                classified: List[str]) -> List[str]:
        """
        분류되지 않은 약물 찾기
        
        Args:
            text: 전체 텍스트
            classified: 이미 분류된 약물 목록
            
        Returns:
            추가 약물 목록
        """
        unclassified = []
        
        # 일반적인 약물 패턴
        drug_patterns = [
            r'(?:항|anti)[\w]+제',  # 항~제
            r'[\w]+(?:정|캡슐|시럽|주사)',  # ~정, ~캡슐 등
            r'[\w]+\s+(?:\d+mg|\d+mcg)',  # 약물명 + 용량
        ]
        
        for pattern in drug_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                # 이미 분류된 약물인지 확인
                is_classified = False
                for classified_drug in classified:
                    if match.lower() in classified_drug.lower():
                        is_classified = True
                        break
                
                if not is_classified and match not in unclassified:
                    # 용량 정보 포함 여부 확인
                    dose = self._extract_dose_from_string(match)
                    if dose:
                        unclassified.append(f"{match}")
                    else:
                        unclassified.append(match)
        
        return unclassified
    
    def _extract_dose_from_string(self, drug_string: str) -> Optional[str]:
        """
        약물 문자열에서 용량 추출
        
        Args:
            drug_string: 약물 문자열
            
        Returns:
            용량 정보 또는 None
        """
        for pattern in self.dose_patterns:
            match = re.search(pattern, drug_string, re.IGNORECASE)
            if match:
                return match.group(0)
        return None
    
    def _format_category_name(self, category: str) -> str:
        """
        카테고리 이름 포맷팅
        
        Args:
            category: 원본 카테고리 이름
            
        Returns:
            포맷팅된 카테고리 이름
        """
        formatting_map = {
            "페니라민": "페니라민",
            "경구용_스테로이드": "경구용 스테로이드",
            "주사용_스테로이드": "주사용 스테로이드",
            "에피네프린": "에피네프린"
        }
        
        return formatting_map.get(category, category)
    
    def analyze_treatment_severity(self, treatment: DrugTreatment) -> str:
        """
        치료 강도 분석
        
        Args:
            treatment: DrugTreatment 객체
            
        Returns:
            치료 강도 ("경증", "중등도", "중증")
        """
        if not treatment.약물치료여부:
            return "치료 없음"
        
        drugs = treatment.치료약물 or []
        
        # 에피네프린 사용 = 중증
        if any("에피네프린" in drug for drug in drugs):
            return "중증"
        
        # 주사용 스테로이드 + 응급실 = 중증
        if any("주사용 스테로이드" in drug for drug in drugs) and treatment.응급실_방문여부:
            return "중증"
        
        # 복수 약물 사용 = 중등도
        if len(drugs) >= 2:
            return "중등도"
        
        # 스테로이드 사용 = 중등도
        if any("스테로이드" in drug for drug in drugs):
            return "중등도"
        
        # 단일 약물 = 경증
        return "경증"
    
    def extract_drug_from_code(self, code: Optional[str], 
                              display: Optional[str]) -> Optional[str]:
        """
        약물 코드와 표시명에서 약물 정보 추출
        
        Args:
            code: 약물 코드
            display: 약물 표시명
            
        Returns:
            약물명 또는 None
        """
        if display:
            return display
        elif code:
            # 코드에서 약물명 추출 시도
            # 예: "387458008" -> 약물 사전에서 조회 (현재는 코드 그대로 반환)
            return f"약물코드: {code}"
        
        return None
