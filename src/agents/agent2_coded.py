"""
Agent2: 코딩된 값 기반 추출
FHIR 리소스의 구조화된 필드에서 ADE 정보 추출
"""

from typing import List, Dict, Optional
from loguru import logger

from ..models import (
    ADE, CulpritDrug, Symptoms, SystemSymptom,
    DrugTreatment, CTCAEGradeEnum, AllergyIntolerance,
    AllergyIntoleranceReaction
)
from ..processors.ctcae_grader import CTCAEGrader
from ..processors.drug_classifier import DrugClassifier
from ..processors.fhir_loader import FHIRBundleLoader
from ..config import CAUSALITY_MAPPING


class Agent2Coded:
    """코딩된 값 기반 ADE 정보 추출 Agent"""
    
    def __init__(self):
        """Agent2 초기화"""
        self.ctcae_grader = CTCAEGrader()
        self.drug_classifier = DrugClassifier()
        self.fhir_loader = FHIRBundleLoader()
        
        logger.info("Agent2 Coded 초기화 완료")
    
    def process_allergy(self, allergy: AllergyIntolerance) -> List[ADE]:
        """
        AllergyIntolerance 리소스의 코딩된 값 처리
        
        Args:
            allergy: AllergyIntolerance 객체
            
        Returns:
            추출된 ADE 목록
        """
        ade_list = []
        
        if not allergy.reaction:
            return ade_list
        
        for reaction in allergy.reaction:
            # 원인 약물 추출
            drugs = self._extract_drugs(reaction)
            
            # 증상 추출
            symptoms = self._extract_symptoms(reaction)
            
            # 인과성 평가 추출
            causality = self._extract_causality(reaction)
            
            # 각 약물과 모든 증상 매핑
            if drugs and symptoms:
                for drug in drugs:
                    ade = self._create_ade(drug, symptoms, reaction, causality)
                    if ade:
                        ade_list.append(ade)
            elif drugs:
                # 증상이 없어도 약물만 있으면 생성
                for drug in drugs:
                    ade = self._create_ade(drug, [], reaction, causality)
                    if ade:
                        ade_list.append(ade)
            elif symptoms:
                # 약물이 없어도 증상만 있으면 생성
                ade = self._create_ade(None, symptoms, reaction, causality)
                if ade:
                    ade_list.append(ade)
        
        return ade_list
    
    def _extract_drugs(self, reaction: AllergyIntoleranceReaction) -> List[CulpritDrug]:
        """
        Reaction에서 원인 약물 추출
        
        Args:
            reaction: AllergyIntoleranceReaction 객체
            
        Returns:
            CulpritDrug 목록
        """
        drugs = []
        
        # substance 필드에서 추출
        if reaction.substance:
            if reaction.substance.coding:
                for coding in reaction.substance.coding:
                    drug = CulpritDrug(
                        drug_name=coding.display or coding.code,
                        drug_code=coding.code,
                        drug_system=coding.system
                    )
                    drugs.append(drug)
            elif reaction.substance.text:
                drug = CulpritDrug(drug_name=reaction.substance.text)
                drugs.append(drug)
        
        return drugs
    
    def _extract_symptoms(self, reaction: AllergyIntoleranceReaction) -> List[Dict[str, str]]:
        """
        Reaction에서 증상 추출
        
        Args:
            reaction: AllergyIntoleranceReaction 객체
            
        Returns:
            증상 정보 목록
        """
        symptoms = []
        
        # manifestation 필드에서 추출
        if reaction.manifestation:
            for manifestation in reaction.manifestation:
                symptom_info = {}
                
                if manifestation.coding:
                    for coding in manifestation.coding:
                        symptom_info['code'] = coding.code
                        symptom_info['system'] = coding.system
                        symptom_info['display'] = coding.display or coding.code
                        symptoms.append(symptom_info)
                elif manifestation.text:
                    symptom_info['display'] = manifestation.text
                    symptoms.append(symptom_info)
        
        return symptoms
    
    def _extract_causality(self, reaction: AllergyIntoleranceReaction) -> Optional[str]:
        """
        Reaction extension에서 인과성 평가 추출
        
        Args:
            reaction: AllergyIntoleranceReaction 객체
            
        Returns:
            인과성 평가 텍스트
        """
        causality = self.fhir_loader.get_causality_from_reaction(reaction)
        
        if causality:
            # 매핑된 한국어 값 반환
            return CAUSALITY_MAPPING.get(causality, causality)
        
        return None
    
    def _create_ade(self, drug: Optional[CulpritDrug], 
                   symptoms: List[Dict[str, str]],
                   reaction: AllergyIntoleranceReaction,
                   causality: Optional[str]) -> Optional[ADE]:
        """
        ADE 객체 생성
        
        Args:
            drug: 원인 약물
            symptoms: 증상 목록
            reaction: Reaction 객체
            causality: 인과성 평가
            
        Returns:
            ADE 객체 또는 None
        """
        try:
            ade = ADE(agent_name="agent2")
            
            # 원인 약물
            ade.culprit_drug = drug
            
            # 증상 발생일 (onset 필드)
            ade.증상_발생일 = reaction.onset
            
            # 시스템별 증상 분류 및 CTCAE grading
            if symptoms:
                ade.증상 = self._classify_and_grade_symptoms(symptoms, reaction)
                ade.증상_CTCAE_grade = self.ctcae_grader.calculate_overall_grade(ade.증상)
            else:
                # severity에서 CTCAE grade 추정
                if reaction.severity:
                    ade.증상_CTCAE_grade = self.ctcae_grader.grade_from_severity_text(reaction.severity)
            
            # 인과성 평가
            ade.인과성평가 = causality
            
            # 상세 설명 (코딩된 정보 요약)
            ade.description_detailed = self._create_summary(drug, symptoms, reaction)
            
            # 약물 치료 정보 (description에서 추출 시도)
            if reaction.description:
                ade.약물치료 = self.drug_classifier.extract_drug_treatment(reaction.description)
            
            return ade
            
        except Exception as e:
            logger.error(f"ADE 생성 실패: {e}")
            return None
    
    def _classify_and_grade_symptoms(self, symptoms: List[Dict[str, str]], 
                                    reaction: AllergyIntoleranceReaction) -> Symptoms:
        """
        증상을 시스템별로 분류하고 CTCAE grading
        
        Args:
            symptoms: 증상 정보 목록
            reaction: Reaction 객체
            
        Returns:
            Symptoms 객체
        """
        # 모든 증상 텍스트 합치기
        symptom_texts = []
        for symptom in symptoms:
            if symptom.get('display'):
                symptom_texts.append(symptom['display'])
        
        combined_text = ' '.join(symptom_texts)
        
        # 시스템별 분류
        classified = self.ctcae_grader.classify_symptoms_by_system(combined_text)
        
        # Symptoms 객체 생성
        symptoms_obj = Symptoms()
        
        for system in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "아나필락시스", "기타"]:
            system_symptoms = classified.get(system, [])
            
            if system_symptoms:
                system_obj = SystemSymptom()
                system_obj.발생여부 = True
                system_obj.구체적인_증상 = system_symptoms
                
                # CTCAE grading
                # severity 정보 활용
                if reaction.severity:
                    base_grade = self.ctcae_grader.grade_from_severity_text(reaction.severity)
                else:
                    base_grade = CTCAEGradeEnum.GRADE_1
                
                system_obj.CTCAE_grade = base_grade
                
                setattr(symptoms_obj, system, system_obj)
        
        # 특별 규칙 적용
        if reaction.description:
            symptoms_obj = self.ctcae_grader.apply_specific_rules(symptoms_obj, reaction.description)
        
        return symptoms_obj
    
    def _create_summary(self, drug: Optional[CulpritDrug],
                       symptoms: List[Dict[str, str]],
                       reaction: AllergyIntoleranceReaction) -> str:
        """
        코딩된 정보 요약 생성
        
        Args:
            drug: 원인 약물
            symptoms: 증상 목록
            reaction: Reaction 객체
            
        Returns:
            요약 문자열
        """
        parts = []
        
        # 약물 정보
        if drug and drug.drug_name:
            parts.append(f"원인약물: {drug.drug_name}")
            if drug.drug_code:
                parts.append(f"(코드: {drug.drug_code})")
        
        # 증상 정보
        if symptoms:
            symptom_names = [s.get('display', '') for s in symptoms if s.get('display')]
            if symptom_names:
                parts.append(f"증상: {', '.join(symptom_names)}")
        
        # 중증도
        if reaction.severity:
            parts.append(f"중증도: {reaction.severity}")
        
        # 발생 시각
        if reaction.onset:
            parts.append(f"발생: {reaction.onset}")
        
        return ' / '.join(parts)
    
    def process_batch(self, allergies: List[AllergyIntolerance]) -> Dict[str, List[ADE]]:
        """
        여러 AllergyIntolerance 배치 처리
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            리소스 ID별 ADE 목록
        """
        results = {}
        
        for allergy in allergies:
            logger.info(f"Agent2 처리 중: {allergy.id}")
            ade_list = self.process_allergy(allergy)
            results[allergy.id] = ade_list
            logger.info(f"Agent2 추출 완료: {len(ade_list)}개 ADE")
        
        return results
