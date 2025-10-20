"""
Excel 형식으로 데이터 출력 (평탄화된 구조)
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
from loguru import logger

from ..models import ProcessedADERecord, FlattenedADERecord, ADE


class ExcelExporter:
    """Excel 출력 클래스"""
    
    def __init__(self, output_dir: Path):
        """
        Excel Exporter 초기화
        
        Args:
            output_dir: 출력 디렉토리 경로
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Excel Exporter 초기화 완료: {self.output_dir}")
    
    def export_batch(self, records: List[ProcessedADERecord], 
                    filename: str = None) -> Path:
        """
        여러 레코드를 Excel 파일로 출력
        
        Args:
            records: ProcessedADERecord 목록
            filename: 출력 파일명 (없으면 자동 생성)
            
        Returns:
            생성된 파일 경로
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ade_export_{timestamp}.xlsx"
        
        output_path = self.output_dir / filename
        
        # 평탄화된 레코드 생성
        flattened_records = self._flatten_records(records)
        
        # ADE DataFrame 생성 (모든 필드 포함)
        df = pd.DataFrame([self._record_to_detailed_dict(r) for r in flattened_records])
        
        # 컬럼 순서 정리
        df = self._reorder_columns(df)
        
        # Challenge Test DataFrame 생성
        challenge_test_df = self._create_challenge_test_df(records)
        
        # Excel 파일로 저장 (여러 시트 포함)
        with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
            # 전체 ADE 데이터 시트
            df.to_excel(writer, sheet_name='전체_ADE', index=False)
            
            # Challenge Test 시트
            if not challenge_test_df.empty:
                challenge_test_df.to_excel(writer, sheet_name='Challenge_Tests', index=False)
            
            # Agent별 시트
            for agent_name in ['agent1', 'agent2', 'agent3']:
                agent_df = df[df['agent_name'] == agent_name]
                if not agent_df.empty:
                    agent_df.to_excel(writer, sheet_name=agent_name, index=False)
            
            # 요약 시트
            summary_df = self._create_summary_df(records)
            summary_df.to_excel(writer, sheet_name='요약', index=False)
            
            # 서식 적용
            self._apply_formatting(writer, df)
        
        logger.info(f"Excel 파일 생성: {output_path} ({len(flattened_records)}개 ADE, {len(challenge_test_df)}개 Challenge Tests)")
        return output_path
    
    def _flatten_records(self, records: List[ProcessedADERecord]) -> List[FlattenedADERecord]:
        """
        중첩된 레코드를 평탄화
        
        Args:
            records: ProcessedADERecord 목록
            
        Returns:
            평탄화된 레코드 목록
        """
        flattened = []
        
        for record in records:
            meta_dict = record.meta_data.model_dump(exclude_none=True)
            
            for ade in record.ADEs:
                flat_record = FlattenedADERecord()
                
                # 메타데이터 설정
                for key, value in meta_dict.items():
                    if hasattr(flat_record, key):
                        setattr(flat_record, key, value)
                
                # ADE 기본 정보
                flat_record.agent_name = ade.agent_name
                flat_record.description_detailed = ade.description_detailed
                
                # 원인 약물
                if ade.culprit_drug:
                    flat_record.drug_name = ade.culprit_drug.drug_name
                    flat_record.drug_code = ade.culprit_drug.drug_code
                    flat_record.drug_system = ade.culprit_drug.drug_system
                
                # 증상 타이밍
                flat_record.증상_발생일 = ade.증상_발생일
                flat_record.증상_발생시간 = ade.증상_발생시간
                
                # 시스템별 증상 평탄화
                if ade.증상:
                    for system in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "기타"]:
                        system_obj = getattr(ade.증상, system)
                        
                        # 발생 여부
                        setattr(flat_record, f"{system}_발생여부", system_obj.발생여부)
                        
                        # 구체적인 증상 (리스트를 문자열로)
                        if system_obj.구체적인_증상:
                            symptoms_str = ", ".join(system_obj.구체적인_증상)
                            setattr(flat_record, f"{system}_구체적인_증상", symptoms_str)
                        
                        # CTCAE grade
                        if system_obj.CTCAE_grade:
                            setattr(flat_record, f"{system}_CTCAE_grade", str(system_obj.CTCAE_grade.value))
                
                # 전체 평가
                if ade.증상_CTCAE_grade:
                    flat_record.증상_CTCAE_grade = str(ade.증상_CTCAE_grade.value)
                flat_record.인과성평가 = ade.인과성평가
                
                # 약물 치료
                if ade.약물치료:
                    flat_record.약물치료여부 = ade.약물치료.약물치료여부
                    if ade.약물치료.치료약물:
                        flat_record.치료약물 = ", ".join(ade.약물치료.치료약물)
                    flat_record.응급실_방문여부 = ade.약물치료.응급실_방문여부
                
                flattened.append(flat_record)
        
        return flattened
    
    def _record_to_detailed_dict(self, record: FlattenedADERecord) -> Dict[str, Any]:
        """
        FlattenedADERecord를 모든 필드를 포함한 상세 딕셔너리로 변환
        
        Args:
            record: FlattenedADERecord 객체
            
        Returns:
            모든 필드가 포함된 딕셔너리
        """
        # 기본 필드
        result = record.model_dump(exclude_none=False)
        
        # 비어있는 필드를 'N/A'로 대체
        for key in result:
            if result[key] is None:
                result[key] = 'N/A'
            elif isinstance(result[key], list) and len(result[key]) == 0:
                result[key] = 'N/A'
            elif isinstance(result[key], list):
                result[key] = ', '.join(map(str, result[key]))
        
        return result
    
    def _create_challenge_test_df(self, records: List[ProcessedADERecord]) -> pd.DataFrame:
        """
        Challenge Test 데이터프레임 생성
        
        Args:
            records: ProcessedADERecord 목록
            
        Returns:
            Challenge Test DataFrame
        """
        challenge_tests_data = []
        
        for record in records:
            meta_dict = record.meta_data.model_dump(exclude_none=True)
            
            for test in record.challenge_tests:
                test_dict = {
                    # 메타데이터 추가
                    'resource_id': meta_dict.get('resource_id', 'N/A'),
                    'identifier_value': meta_dict.get('identifier_value', 'N/A'),
                    'recorded_date': meta_dict.get('recorded_date', 'N/A'),
                    'onset_date': meta_dict.get('onset_date', 'N/A'),
                    
                    # Challenge Test 정보
                    '검사_약물': test.test_drug or 'N/A',
                    '검사_날짜': test.test_date or 'N/A',
                    '검사_종류': test.test_type or 'N/A',
                    '검사_결과': test.test_result or 'N/A',
                    '결과_onset_분': test.결과_onset_분 if test.결과_onset_분 else 'N/A',
                    '결과_상세': test.결과_상세 or 'N/A',
                    'protocol': test.protocol.model_dump() if test.protocol else 'N/A'
                }
                challenge_tests_data.append(test_dict)
        
        return pd.DataFrame(challenge_tests_data)
    
    def _reorder_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        컬럼 순서 정리
        
        Args:
            df: 원본 DataFrame
            
        Returns:
            정리된 DataFrame
        """
        # 원하는 컬럼 순서
        column_order = [
            # 메타데이터
            'identifier_value', 'reference_id', 'resource_id',
            'onset_date', 'recorded_date', 'note', 'description_total',
            
            # Agent 정보
            'agent_name', 'description_detailed',
            
            # 원인 약물
            'drug_name', 'drug_code', 'drug_system',
            
            # 증상 타이밍
            '증상_발생일', '증상_발생시간',
            
            # 시스템별 증상 (피부)
            '피부_발생여부', '피부_구체적인_증상', '피부_CTCAE_grade',
            
            # 시스템별 증상 (호흡기계)
            '호흡기계_발생여부', '호흡기계_구체적인_증상', '호흡기계_CTCAE_grade',
            
            # 시스템별 증상 (소화기계)
            '소화기계_발생여부', '소화기계_구체적인_증상', '소화기계_CTCAE_grade',
            
            # 시스템별 증상 (심혈관계)
            '심혈관계_발생여부', '심혈관계_구체적인_증상', '심혈관계_CTCAE_grade',
            
            # 시스템별 증상 (신경계)
            '신경계_발생여부', '신경계_구체적인_증상', '신경계_CTCAE_grade',
            
            # 시스템별 증상 (기타)
            '기타_발생여부', '기타_구체적인_증상', '기타_CTCAE_grade',
            
            # 전체 평가
            '증상_CTCAE_grade', '인과성평가',
            
            # 약물 치료
            '약물치료여부', '치료약물', '응급실_방문여부'
        ]
        
        # 존재하는 컬럼만 선택
        existing_columns = [col for col in column_order if col in df.columns]
        
        # 순서대로 정렬
        return df[existing_columns]
    
    def _create_summary_df(self, records: List[ProcessedADERecord]) -> pd.DataFrame:
        """
        요약 DataFrame 생성
        
        Args:
            records: ProcessedADERecord 목록
            
        Returns:
            요약 DataFrame
        """
        summary_data = []
        
        # 전체 통계
        total_records = len(records)
        total_ades = sum(len(r.ADEs) for r in records)
        
        # Agent별 통계
        agent_counts = {"agent1": 0, "agent2": 0, "agent3": 0}
        severity_counts = {}
        drug_list = set()
        
        for record in records:
            for ade in record.ADEs:
                # Agent 카운트
                if ade.agent_name in agent_counts:
                    agent_counts[ade.agent_name] += 1
                
                # 중증도 카운트
                if ade.증상_CTCAE_grade:
                    grade = str(ade.증상_CTCAE_grade.value)
                    severity_counts[grade] = severity_counts.get(grade, 0) + 1
                
                # 약물 수집
                if ade.culprit_drug and ade.culprit_drug.drug_name:
                    drug_list.add(ade.culprit_drug.drug_name)
        
        # 요약 데이터 구성
        summary_data.append({
            '항목': '전체 레코드 수',
            '값': total_records
        })
        summary_data.append({
            '항목': '전체 ADE 수',
            '값': total_ades
        })
        
        for agent, count in agent_counts.items():
            summary_data.append({
                '항목': f'{agent} ADE 수',
                '값': count
            })
        
        for grade, count in sorted(severity_counts.items()):
            summary_data.append({
                '항목': f'CTCAE Grade {grade}',
                '값': count
            })
        
        summary_data.append({
            '항목': '고유 약물 수',
            '값': len(drug_list)
        })
        
        return pd.DataFrame(summary_data)
    
    def _apply_formatting(self, writer: pd.ExcelWriter, df: pd.DataFrame):
        """
        Excel 서식 적용
        
        Args:
            writer: ExcelWriter 객체
            df: DataFrame
        """
        workbook = writer.book
        
        # 헤더 서식
        header_format = workbook.add_format({
            'bold': True,
            'text_wrap': True,
            'valign': 'top',
            'fg_color': '#D7E4BD',
            'border': 1
        })
        
        # 각 시트에 서식 적용
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            
            # 컬럼 너비 자동 조정
            for i, col in enumerate(df.columns):
                max_len = max(
                    df[col].astype(str).map(len).max(),
                    len(col)
                ) + 2
                worksheet.set_column(i, i, min(max_len, 50))
            
            # 헤더 행 높이
            worksheet.set_row(0, 30)
    
    def export_comparison(self, records: List[ProcessedADERecord], 
                         filename: str = None) -> Path:
        """
        Agent 비교 Excel 파일 생성
        
        Args:
            records: ProcessedADERecord 목록
            filename: 출력 파일명
            
        Returns:
            생성된 파일 경로
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ade_comparison_{timestamp}.xlsx"
        
        output_path = self.output_dir / filename
        
        # 리소스별로 Agent 결과 비교 테이블 생성
        comparison_data = []
        
        for record in records:
            resource_id = record.meta_data.resource_id
            
            # Agent별 결과 수집
            agent_results = {"agent1": [], "agent2": [], "agent3": []}
            
            for ade in record.ADEs:
                if ade.agent_name in agent_results:
                    drug_name = ade.culprit_drug.drug_name if ade.culprit_drug else "Unknown"
                    grade = str(ade.증상_CTCAE_grade.value) if ade.증상_CTCAE_grade else "N/A"
                    agent_results[ade.agent_name].append(f"{drug_name} (Grade {grade})")
            
            comparison_data.append({
                'Resource ID': resource_id,
                'Agent1 결과': '\n'.join(agent_results['agent1']) or 'No data',
                'Agent2 결과': '\n'.join(agent_results['agent2']) or 'No data',
                'Agent3 결과': '\n'.join(agent_results['agent3']) or 'No data'
            })
        
        # DataFrame 생성 및 저장
        df = pd.DataFrame(comparison_data)
        df.to_excel(output_path, sheet_name='Agent_비교', index=False)
        
        logger.info(f"비교 Excel 파일 생성: {output_path}")
        return output_path
