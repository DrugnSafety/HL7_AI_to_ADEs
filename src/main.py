"""
FHIR AllergyIntolerance ADE 추출 시스템 메인 파일
고도화된 Agent1과 Challenge Test 추출 지원
"""

import argparse
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger

from .models import ProcessedADERecord, MetaData, ADE, ChallengeTest
from .processors.fhir_loader import FHIRBundleLoader
from .agents import Agent1LLM, Agent2Coded, Agent3Test
from .exporters import JSONExporter, ExcelExporter
from .config import settings


class ADEProcessor:
    """ADE 처리 메인 클래스"""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 api_keys: Optional[List[str]] = None):
        """
        ADE Processor 초기화
        
        Args:
            api_key: OpenAI API 키 (없으면 설정에서 가져옴)
            model: 사용할 GPT 모델 (옵션)
            api_keys: 여러 개의 API 키 목록
        """
        # 로거 설정
        self._setup_logger()
        
        # API 키 관리
        self.api_keys = api_keys or settings.openai_api_keys or []
        if api_key and api_key not in self.api_keys:
            self.api_keys.insert(0, api_key)
        
        # 컴포넌트 초기화 (첫 번째 API 키 사용)
        self.fhir_loader = FHIRBundleLoader()
        self.agent1 = Agent1LLM(api_key or (self.api_keys[0] if self.api_keys else None), 
                               model=model, api_key_index=0)
        self.agent2 = Agent2Coded()
        self.agent3 = Agent3Test()  # 하위 호환성을 위해 유지
        
        # Exporter 초기화
        self.json_exporter = JSONExporter(settings.output_dir)
        self.excel_exporter = ExcelExporter(settings.output_dir)
        
        logger.info("ADE Processor 초기화 완료")
    
    def _setup_logger(self):
        """로거 설정"""
        logger.remove()  # 기본 핸들러 제거
        
        # 콘솔 출력
        logger.add(
            sink=lambda msg: print(msg, end=''),
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
            level=settings.log_level
        )
        
        # 파일 출력 (설정된 경우)
        if settings.log_file:
            logger.add(
                settings.log_file,
                rotation="10 MB",
                retention="7 days",
                level=settings.log_level
            )
    
    def process_file(self, file_path: str, agent_selection: Optional[List[str]] = None, parallel: bool = True) -> List[ProcessedADERecord]:
        """
        단일 FHIR Bundle 파일을 처리
        
        Args:
            file_path: 처리할 파일 경로
            agent_selection: 사용할 Agent 목록 (옵션)
            parallel: 병렬 처리 여부
            
        Returns:
            처리된 ADE 레코드 목록
        """
        logger.info(f"파일 처리 시작: {file_path}")
        
        # 1. FHIR Bundle 로드
        allergies, patients = self.fhir_loader.load_bundle(file_path)
        
        if not allergies:
            logger.warning("AllergyIntolerance 리소스를 찾을 수 없습니다")
            return []
        
        # 2. Agent 실행
        if parallel:
            agent_results = self._process_parallel(allergies)
        else:
            agent_results = self._process_sequential(allergies)
            
        # 3. 결과 통합
        processed_records = self._integrate_results(allergies, agent_results)
        
        logger.info(f"파일 처리 완료: {len(processed_records)}개 레코드")
        return processed_records
    
    def _process_parallel(self, allergies: List[Any]) -> Dict[str, Any]:
        """
        Agent 병렬 처리
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            Agent별 처리 결과
        """
        logger.info("Agent 병렬 처리 시작")
        results = {
            "agent1_ades": {},
            "agent1_challenges": {},
            "agent2": {},
            "agent3": {}
        }
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            # Agent1은 튜플을 반환하므로 특별 처리
            agent1_future = executor.submit(self.agent1.process_batch, allergies)
            agent2_future = executor.submit(self.agent2.process_batch, allergies)
            agent3_future = executor.submit(self.agent3.process_batch, allergies)
            
            futures = {
                agent1_future: "agent1",
                agent2_future: "agent2",
                agent3_future: "agent3"
            }
            
            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    if agent_name == "agent1":
                        # Agent1은 (ade_dict, challenge_test_dict) 튜플 반환
                        ade_results, challenge_results = future.result()
                        results["agent1_ades"] = ade_results
                        results["agent1_challenges"] = challenge_results
                        logger.info(f"Agent1 처리 완료 - ADEs: {sum(len(v) for v in ade_results.values())}개, "
                                  f"Challenge Tests: {sum(len(v) for v in challenge_results.values())}개")
                    else:
                        agent_results = future.result()
                        results[agent_name] = agent_results
                        logger.info(f"{agent_name} 처리 완료")
                except Exception as e:
                    logger.error(f"{agent_name} 처리 실패: {e}")
                    if agent_name == "agent1":
                        results["agent1_ades"] = {}
                        results["agent1_challenges"] = {}
                    else:
                        results[agent_name] = {}
        
        return results
    
    def _process_sequential(self, allergies: List[Any]) -> Dict[str, Any]:
        """
        Agent 순차 처리
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            Agent별 처리 결과
        """
        logger.info("Agent 순차 처리 시작")
        results = {
            "agent1_ades": {},
            "agent1_challenges": {},
            "agent2": {},
            "agent3": {}
        }
        
        try:
            # Agent1은 튜플을 반환
            ade_results, challenge_results = self.agent1.process_batch(allergies)
            results["agent1_ades"] = ade_results
            results["agent1_challenges"] = challenge_results
            logger.info(f"Agent1 처리 완료 - ADEs: {sum(len(v) for v in ade_results.values())}개, "
                       f"Challenge Tests: {sum(len(v) for v in challenge_results.values())}개")
        except Exception as e:
            logger.error(f"Agent1 처리 실패: {e}")
            results["agent1_ades"] = {}
            results["agent1_challenges"] = {}
        
        try:
            results["agent2"] = self.agent2.process_batch(allergies)
            logger.info("Agent2 처리 완료")
        except Exception as e:
            logger.error(f"Agent2 처리 실패: {e}")
            results["agent2"] = {}
        
        try:
            results["agent3"] = self.agent3.process_batch(allergies)
            logger.info("Agent3 처리 완료")
        except Exception as e:
            logger.error(f"Agent3 처리 실패: {e}")
            results["agent3"] = {}
        
        return results
    
    def _integrate_results(self, allergies: List[Any], 
                          agent_results: Dict[str, Any]) -> List[ProcessedADERecord]:
        """
        Agent 결과 통합
        
        Args:
            allergies: AllergyIntolerance 목록
            agent_results: Agent별 처리 결과
            
        Returns:
            통합된 ProcessedADERecord 목록
        """
        processed_records = []
        
        for allergy in allergies:
            # 메타데이터 추출
            meta_data = self.fhir_loader.extract_meta_data(allergy)
            
            # 각 Agent의 ADE 수집
            all_ades = []
            
            # Agent1 ADE 결과
            if "agent1_ades" in agent_results and allergy.id in agent_results["agent1_ades"]:
                all_ades.extend(agent_results["agent1_ades"][allergy.id])
            
            # Agent2 결과
            if "agent2" in agent_results and allergy.id in agent_results["agent2"]:
                all_ades.extend(agent_results["agent2"][allergy.id])
            
            # Agent3 결과 (하위 호환성)
            if "agent3" in agent_results and allergy.id in agent_results["agent3"]:
                all_ades.extend(agent_results["agent3"][allergy.id])
            
            # Challenge Test 수집
            all_challenge_tests = []
            if "agent1_challenges" in agent_results and allergy.id in agent_results["agent1_challenges"]:
                all_challenge_tests.extend(agent_results["agent1_challenges"][allergy.id])
            
            # ProcessedADERecord 생성
            record = ProcessedADERecord(
                meta_data=meta_data,
                ADEs=all_ades,
                challenge_tests=all_challenge_tests
            )
            
            processed_records.append(record)
        
        # 통계 로깅
        total_ades = sum(len(r.ADEs) for r in processed_records)
        total_challenges = sum(len(r.challenge_tests) for r in processed_records)
        agent1_ades = sum(1 for r in processed_records for ade in r.ADEs if ade.agent_name == "agent1")
        agent2_ades = sum(1 for r in processed_records for ade in r.ADEs if ade.agent_name == "agent2")
        agent3_ades = sum(1 for r in processed_records for ade in r.ADEs if ade.agent_name == "agent3")
        
        logger.info(f"결과 통합 완료:")
        logger.info(f"  - 전체 ADE: {total_ades}개")
        logger.info(f"    * Agent1: {agent1_ades}개")
        logger.info(f"    * Agent2: {agent2_ades}개")
        logger.info(f"    * Agent3: {agent3_ades}개")
        logger.info(f"  - Challenge Tests: {total_challenges}개")
        
        return processed_records
    
    def export_results(self, records: List[ProcessedADERecord], 
                      format: str = "both") -> Dict[str, Path]:
        """
        결과 내보내기
        
        Args:
            records: 처리된 레코드 목록
            format: 출력 형식 ("json", "excel", "both")
            
        Returns:
            생성된 파일 경로 딕셔너리
        """
        output_files = {}
        
        if format in ["json", "both"]:
            # JSON 출력
            json_files = self.json_exporter.export(records)
            output_files.update(json_files)
            logger.info(f"JSON 출력 완료: {list(json_files.values())}")
        
        if format in ["excel", "both"]:
            # Excel 출력
            excel_file = self.excel_exporter.export(records)
            output_files["excel"] = excel_file
            logger.info(f"Excel 출력 완료: {excel_file}")
        
        return output_files


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description="FHIR AllergyIntolerance ADE 추출 시스템")
    parser.add_argument("input_file", type=str, help="처리할 FHIR Bundle 파일 경로")
    parser.add_argument("--output-dir", type=str, default="output", help="출력 디렉토리")
    parser.add_argument("--format", type=str, choices=["json", "excel", "both"], 
                       default="both", help="출력 형식")
    parser.add_argument("--api-key", type=str, help="OpenAI API 키")
    parser.add_argument("--parallel", action="store_true", help="Agent 병렬 처리")
    parser.add_argument("--log-level", type=str, default="INFO", 
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="로그 레벨")
    
    args = parser.parse_args()
    
    # 설정 업데이트
    settings.output_dir = args.output_dir
    settings.log_level = args.log_level
    settings.parallel_agents = args.parallel
    
    # API 키 설정
    api_key = args.api_key or settings.openai_api_key
    
    # 파일 경로 확인
    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"파일을 찾을 수 없습니다: {input_path}")
        return 1
    
    try:
        # Processor 초기화 및 실행
        processor = ADEProcessor(api_key)
        records = processor.process_file(input_path, parallel=args.parallel)
        
        if records:
            # 결과 내보내기
            output_files = processor.export_results(records, args.format)
            logger.info(f"처리 완료: {len(records)}개 레코드")
            logger.info(f"출력 파일: {list(output_files.values())}")
            return 0
        else:
            logger.warning("처리된 레코드가 없습니다")
            return 1
            
    except Exception as e:
        logger.error(f"처리 중 오류 발생: {e}")
        return 1


if __name__ == "__main__":
    exit(main())