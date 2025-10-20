"""
JSON 형식으로 데이터 출력
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
from loguru import logger
import orjson

from ..models import ProcessedADERecord, ADE, MetaData


class JSONExporter:
    """JSON 출력 클래스"""
    
    def __init__(self, output_dir: Path):
        """
        JSON Exporter 초기화
        
        Args:
            output_dir: 출력 디렉토리 경로
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"JSON Exporter 초기화 완료: {self.output_dir}")
    
    def export_single(self, record: ProcessedADERecord, 
                     filename: str = None) -> Path:
        """
        단일 레코드를 JSON 파일로 출력
        
        Args:
            record: ProcessedADERecord 객체
            filename: 출력 파일명 (없으면 자동 생성)
            
        Returns:
            생성된 파일 경로
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            resource_id = record.meta_data.resource_id or "unknown"
            filename = f"ade_{resource_id}_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        # Pydantic 모델을 딕셔너리로 변환
        data = record.model_dump(exclude_none=True)
        
        # 날짜 형식 정리
        data = self._format_dates(data)
        
        # JSON 파일로 저장 (orjson 사용)
        with open(output_path, 'wb') as f:
            f.write(orjson.dumps(
                data,
                option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS
            ))
        
        logger.info(f"JSON 파일 생성: {output_path}")
        return output_path
    
    def export_batch(self, records: List[ProcessedADERecord], 
                    filename: str = None) -> Path:
        """
        여러 레코드를 하나의 JSON 파일로 출력
        
        Args:
            records: ProcessedADERecord 목록
            filename: 출력 파일명 (없으면 자동 생성)
            
        Returns:
            생성된 파일 경로
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ade_batch_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        # 모든 레코드를 딕셔너리 목록으로 변환
        data_list = []
        for record in records:
            data = record.model_dump(exclude_none=True)
            data = self._format_dates(data)
            data_list.append(data)
        
        # 전체 구조 생성
        output_data = {
            "processing_timestamp": datetime.now().isoformat(),
            "total_records": len(records),
            "records": data_list
        }
        
        # JSON 파일로 저장
        with open(output_path, 'wb') as f:
            f.write(orjson.dumps(
                output_data,
                option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS
            ))
        
        logger.info(f"배치 JSON 파일 생성: {output_path} ({len(records)}개 레코드)")
        return output_path
    
    def export_by_agent(self, records: List[ProcessedADERecord], 
                       filename: str = None) -> Dict[str, Path]:
        """
        Agent별로 분리하여 JSON 파일 출력
        
        Args:
            records: ProcessedADERecord 목록
            filename: 기본 파일명 (없으면 자동 생성)
            
        Returns:
            Agent별 파일 경로 딕셔너리
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_paths = {}
        
        # Agent별로 데이터 분리
        agent_data = {
            "agent1": [],
            "agent2": [],
            "agent3": []
        }
        
        for record in records:
            for ade in record.ADEs:
                agent_name = ade.agent_name
                if agent_name in agent_data:
                    # 메타데이터와 함께 저장
                    ade_with_meta = {
                        "meta_data": record.meta_data.model_dump(exclude_none=True),
                        "ade": ade.model_dump(exclude_none=True)
                    }
                    ade_with_meta = self._format_dates(ade_with_meta)
                    agent_data[agent_name].append(ade_with_meta)
        
        # 각 Agent별로 파일 생성
        for agent_name, data_list in agent_data.items():
            if data_list:
                agent_filename = f"ade_{agent_name}_{timestamp}.json"
                output_path = self.output_dir / agent_filename
                
                output_data = {
                    "agent": agent_name,
                    "processing_timestamp": datetime.now().isoformat(),
                    "total_ades": len(data_list),
                    "data": data_list
                }
                
                with open(output_path, 'wb') as f:
                    f.write(orjson.dumps(
                        output_data,
                        option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS
                    ))
                
                output_paths[agent_name] = output_path
                logger.info(f"{agent_name} JSON 파일 생성: {output_path} ({len(data_list)}개 ADE)")
        
        return output_paths
    
    def _format_dates(self, data: Any) -> Any:
        """
        날짜 형식 정리 (재귀적)
        
        Args:
            data: 정리할 데이터
            
        Returns:
            날짜 형식이 정리된 데이터
        """
        if isinstance(data, dict):
            return {k: self._format_dates(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._format_dates(item) for item in data]
        elif isinstance(data, datetime):
            return data.isoformat()
        else:
            return data
    
    def create_summary(self, records: List[ProcessedADERecord]) -> Dict[str, Any]:
        """
        전체 데이터 요약 생성
        
        Args:
            records: ProcessedADERecord 목록
            
        Returns:
            요약 정보 딕셔너리
        """
        summary = {
            "total_records": len(records),
            "total_ades": sum(len(r.ADEs) for r in records),
            "by_agent": {
                "agent1": 0,
                "agent2": 0,
                "agent3": 0
            },
            "by_severity": {},
            "drugs": set(),
            "processing_timestamp": datetime.now().isoformat()
        }
        
        for record in records:
            for ade in record.ADEs:
                # Agent별 카운트
                if ade.agent_name in summary["by_agent"]:
                    summary["by_agent"][ade.agent_name] += 1
                
                # 중증도별 카운트
                if ade.증상_CTCAE_grade:
                    grade = str(ade.증상_CTCAE_grade)
                    summary["by_severity"][grade] = summary["by_severity"].get(grade, 0) + 1
                
                # 약물 수집
                if ade.culprit_drug and ade.culprit_drug.drug_name:
                    summary["drugs"].add(ade.culprit_drug.drug_name)
        
        # set을 list로 변환
        summary["drugs"] = list(summary["drugs"])
        
        return summary
