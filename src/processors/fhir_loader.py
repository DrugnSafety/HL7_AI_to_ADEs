"""
FHIR Bundle 로더
AllergyIntolerance와 Patient 리소스 추출
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from ..models import AllergyIntolerance, AllergyIntoleranceReaction, MetaData


class FHIRBundleLoader:
    """FHIR Bundle 로더 클래스"""
    
    def __init__(self):
        self.allergies: List[AllergyIntolerance] = []
        self.patients: Dict[str, Dict[str, Any]] = {}
        self.raw_data: Optional[Dict[str, Any]] = None
    
    def load_bundle(self, file_path: Path) -> Tuple[List[AllergyIntolerance], Dict[str, Dict[str, Any]]]:
        """
        FHIR Bundle 파일 로드
        
        Args:
            file_path: Bundle 파일 경로
            
        Returns:
            Tuple[알레르기 리소스 목록, 환자 리소스 딕셔너리]
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.raw_data = json.load(f)
            
            logger.info(f"Bundle 파일 로드 완료: {file_path}")
            
            # Bundle 타입 확인
            if self.raw_data.get('resourceType') == 'Bundle':
                self._process_bundle()
            else:
                # 단일 리소스 처리
                self._process_single_resource(self.raw_data)
            
            logger.info(f"추출 완료 - AllergyIntolerance: {len(self.allergies)}개, Patient: {len(self.patients)}개")
            
            return self.allergies, self.patients
            
        except Exception as e:
            logger.error(f"Bundle 로드 실패: {e}")
            raise
    
    def _process_bundle(self):
        """Bundle 내의 리소스 처리"""
        entries = self.raw_data.get('entry', [])
        
        for entry in entries:
            resource = entry.get('resource', {})
            self._process_single_resource(resource)
    
    def _process_single_resource(self, resource: Dict[str, Any]):
        """단일 리소스 처리"""
        resource_type = resource.get('resourceType')
        
        if resource_type == 'AllergyIntolerance':
            self._process_allergy_intolerance(resource)
        elif resource_type == 'Patient':
            self._process_patient(resource)
    
    def _process_allergy_intolerance(self, resource: Dict[str, Any]):
        """AllergyIntolerance 리소스 처리"""
        try:
            allergy = AllergyIntolerance(**resource)
            self.allergies.append(allergy)
            logger.debug(f"AllergyIntolerance 추출: {allergy.id}")
        except Exception as e:
            logger.warning(f"AllergyIntolerance 파싱 실패: {e}")
    
    def _process_patient(self, resource: Dict[str, Any]):
        """Patient 리소스 처리"""
        try:
            patient_id = resource.get('id')
            if patient_id:
                self.patients[patient_id] = resource
                logger.debug(f"Patient 추출: {patient_id}")
        except Exception as e:
            logger.warning(f"Patient 파싱 실패: {e}")
    
    def extract_meta_data(self, allergy: AllergyIntolerance) -> MetaData:
        """
        AllergyIntolerance에서 메타데이터 추출
        
        Args:
            allergy: AllergyIntolerance 리소스
            
        Returns:
            MetaData 객체
        """
        meta_data = MetaData()
        
        # identifier_value 추출
        if allergy.identifier:
            meta_data.identifier_value = allergy.identifier[0].value
        
        # reference_id 추출 (patient reference)
        if allergy.patient:
            meta_data.reference_id = allergy.patient.reference
        
        # resource_id 추출
        meta_data.resource_id = allergy.id
        
        # onset_date 추출 (수정: onsetDateTime 사용)
        meta_data.onset_date = allergy.onsetDateTime
        
        # recorded_date 추출
        meta_data.recorded_date = allergy.recordedDate
        
        # note 추출
        if allergy.note:
            note_texts = [note.text for note in allergy.note if note.text]
            meta_data.note = ' '.join(note_texts)
        
        # description_total 추출 (모든 reaction의 description 합치기)
        descriptions = []
        if allergy.reaction:
            for reaction in allergy.reaction:
                if reaction.description:
                    descriptions.append(reaction.description)
        meta_data.description_total = '\n'.join(descriptions)
        
        return meta_data
    
    def get_patient_info(self, patient_ref: str) -> Optional[Dict[str, Any]]:
        """
        환자 참조로 환자 정보 조회
        
        Args:
            patient_ref: 환자 참조 (예: "Patient/10342")
            
        Returns:
            환자 정보 딕셔너리 또는 None
        """
        if not patient_ref:
            return None
        
        # "Patient/10342" 형식에서 ID 추출
        patient_id = patient_ref.split('/')[-1] if '/' in patient_ref else patient_ref
        return self.patients.get(patient_id)
    
    def get_causality_from_reaction(self, reaction: AllergyIntoleranceReaction) -> Optional[str]:
        """
        Reaction extension에서 인과성 평가 추출
        
        Args:
            reaction: AllergyIntoleranceReaction 객체
            
        Returns:
            인과성 평가 코드 또는 None
        """
        if not reaction.extension:
            return None
        
        for ext in reaction.extension:
            if ext.url and 'allergy-reaction-causality' in ext.url:
                if ext.valueCodeableConcept and ext.valueCodeableConcept.coding:
                    for coding in ext.valueCodeableConcept.coding:
                        if coding.code:
                            return coding.code
        
        return None
    
    @staticmethod
    def validate_bundle_structure(file_path: Path) -> bool:
        """
        Bundle 파일 구조 검증
        
        Args:
            file_path: 검증할 파일 경로
            
        Returns:
            유효한 구조인지 여부
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Bundle 또는 단일 리소스 확인
            resource_type = data.get('resourceType')
            if resource_type == 'Bundle':
                return 'entry' in data
            elif resource_type in ['AllergyIntolerance', 'Patient']:
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Bundle 구조 검증 실패: {e}")
            return False
