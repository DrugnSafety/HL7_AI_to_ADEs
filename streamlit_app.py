"""
FHIR AllergyIntolerance ADE 추출 시스템 Streamlit UI
고도화된 프롬프트 및 Challenge Test 추출 기능 포함
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import json
import tempfile
from datetime import datetime
import sys
import os
from typing import List, Dict, Any, Optional
from loguru import logger

# 모듈 경로 추가
sys.path.insert(0, str(Path(__file__).parent))

from src.main import ADEProcessor
from src.config import settings
from src.models import ProcessedADERecord, ChallengeTest, MetaData
from src.agents.agent1_simple import Agent1Simple
from src.agents.agent1_llm import Agent1LLM
from src.processors.fhir_loader import FHIRBundleLoader


# 페이지 설정
st.set_page_config(
    page_title="ADE & Challenge Test 추출 시스템",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일
st.markdown("""
<style>
    .stAlert {
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .dataframe {
        font-size: 0.9rem;
    }
    .challenge-test-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #0066cc;
    }
    .ade-card {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #ff9800;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """세션 상태 초기화"""
    if 'processor' not in st.session_state:
        st.session_state.processor = None
    if 'processed_records' not in st.session_state:
        st.session_state.processed_records = None
    if 'challenge_tests' not in st.session_state:
        st.session_state.challenge_tests = {}
    if 'output_files' not in st.session_state:
        st.session_state.output_files = {}
    if 'use_simple_agent' not in st.session_state:
        st.session_state.use_simple_agent = False
    if 'selected_model' not in st.session_state:
        st.session_state.selected_model = "gpt-4o-mini"
    if 'api_keys' not in st.session_state:
        st.session_state.api_keys = []


def create_processor(api_key: str = None, use_simple: bool = False, model: str = None, 
                    api_keys: List[str] = None):
    """ADE Processor 생성"""
    try:
        if use_simple or (not api_key and not api_keys):
            # Simple Agent 사용 (API 키 불필요)
            st.session_state.processor = "simple"
            st.session_state.use_simple_agent = True
            st.session_state.selected_model = None
            return True
        else:
            # LLM Agent 사용
            processor = ADEProcessor(api_key=api_key, model=model, api_keys=api_keys)
            st.session_state.processor = processor
            st.session_state.use_simple_agent = False
            st.session_state.selected_model = model
            return True
    except Exception as e:
        st.error(f"Processor 초기화 실패: {e}")
        import traceback
        st.error(traceback.format_exc())
        return False


def process_file_simple(uploaded_file):
    """Simple Agent로 파일 처리 (API 키 불필요)"""
    try:
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = Path(tmp_file.name)
        
        # FHIR 파일 로드
        loader = FHIRBundleLoader()
        allergies, patients = loader.load_bundle(tmp_path)
        
        # Agent1 Simple로 처리
        agent1 = Agent1Simple()
        ade_results, challenge_test_results = agent1.process_batch(allergies)
        
        # Agent2 Coded로도 처리 (코딩된 값 추출)
        from src.agents.agent2_coded import Agent2Coded
        agent2 = Agent2Coded()
        agent2_results = agent2.process_batch(allergies)
        
        # ProcessedADERecord 형식으로 변환
        records = []
        for allergy in allergies:
            # description_total 추출
            description_total = ""
            if allergy.reaction:
                descriptions = []
                for reaction in allergy.reaction:
                    if reaction.description:
                        descriptions.append(reaction.description)
                description_total = "\n\n".join(descriptions)
            
            # MetaData 생성
            meta_data = MetaData(
                resource_id=allergy.id,
                identifier_value=allergy.identifier[0].value if allergy.identifier else None,
                recorded_date=allergy.recordedDate,
                onset_date=allergy.onsetDateTime,
                note=allergy.note[0].text if allergy.note else None,
                description_total=description_total
            )
            
            # 두 Agent의 ADE 합치기
            all_ades = []
            all_ades.extend(ade_results.get(allergy.id, []))
            all_ades.extend(agent2_results.get(allergy.id, []))
            
            record = ProcessedADERecord(
                meta_data=meta_data,
                ADEs=all_ades,
                challenge_tests=challenge_test_results.get(allergy.id, [])
            )
            records.append(record)
        
        # Challenge Test 결과 저장
        st.session_state.challenge_tests = challenge_test_results
        
        # 임시 파일 삭제
        tmp_path.unlink()
        
        logger.info(f"Simple Agent 처리 완료: {len(records)}개 레코드, "
                   f"Agent1 ADEs: {sum(len(v) for v in ade_results.values())}개, "
                   f"Agent2 ADEs: {sum(len(v) for v in agent2_results.values())}개, "
                   f"Challenge Tests: {sum(len(v) for v in challenge_test_results.values())}개")
        
        return records
        
    except Exception as e:
        st.error(f"Simple Agent 파일 처리 실패: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None


def process_file_llm(uploaded_file, parallel: bool = True):
    """LLM Agent로 파일 처리"""
    if st.session_state.processor is None or st.session_state.processor == "simple":
        st.error("먼저 OpenAI API 키를 설정해주세요")
        return None
    
    try:
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = Path(tmp_file.name)
        
        # 병렬 처리 설정
        settings.parallel_agents = parallel
        
        # 파일 처리 (이미 challenge test 추출 포함)
        with st.spinner("파일 처리 중... (시간이 걸릴 수 있습니다)"):
            records = st.session_state.processor.process_file(tmp_path)
        
        # 임시 파일 삭제
        tmp_path.unlink()
        
        return records
        
    except Exception as e:
        st.error(f"LLM Agent 파일 처리 실패: {e}")
        return None


def display_token_usage(usage_report):
    """토큰 사용량 표시"""
    if not usage_report:
        return
    
    st.sidebar.markdown("### 🔧 모델 및 토큰 사용량")
    st.sidebar.info(f"**사용 모델**: {usage_report.get('model', 'N/A')}")
    st.sidebar.info(f"**API 키 개수**: {usage_report.get('api_key_count', 1)}개")
    
    token_usage = usage_report.get('token_usage', {})
    if token_usage:
        st.sidebar.metric("프롬프트 토큰", f"{token_usage.get('prompt_tokens', 0):,}")
        st.sidebar.metric("완성 토큰", f"{token_usage.get('completion_tokens', 0):,}")
        st.sidebar.metric("총 토큰", f"{token_usage.get('total_tokens', 0):,}")
        st.sidebar.metric("예상 비용", f"${usage_report.get('estimated_cost', 0):.4f}")
    
    cache_stats = usage_report.get('cache_stats', {})
    if cache_stats:
        st.sidebar.markdown("### 📊 캐시 통계")
        st.sidebar.text(f"히트: {cache_stats.get('hits', 0)}")
        st.sidebar.text(f"미스: {cache_stats.get('misses', 0)}")
        st.sidebar.text(f"캐시 크기: {cache_stats.get('size', 0)}")
    
    error_stats = usage_report.get('error_stats', {})
    if error_stats and any(error_stats.values()):
        st.sidebar.markdown("### ⚠️ 오류 통계")
        for key, value in error_stats.items():
            if value > 0:
                st.sidebar.text(f"{key}: {value}")


def display_summary(records):
    """처리 요약 표시"""
    if not records:
        return
    
    total_records = len(records)
    total_ades = sum(len(r.ADEs) for r in records)
    total_challenge_tests = sum(len(r.challenge_tests) for r in records)
    
    agent_counts = {"agent1": 0, "agent2": 0}
    severity_counts = {}
    test_type_counts = {}
    test_result_counts = {"양성": 0, "음성": 0, "equivocal": 0, "기타": 0}
    anaphylaxis_count = 0  # 아나필락시스 카운트 추가
    
    for record in records:
        # ADE 통계
        for ade in record.ADEs:
            if ade.agent_name in ["agent1", "agent1_simple"]:
                agent_counts["agent1"] += 1
            elif ade.agent_name == "agent2":
                agent_counts["agent2"] += 1
            
            if ade.증상_CTCAE_grade:
                grade = str(ade.증상_CTCAE_grade.value) if hasattr(ade.증상_CTCAE_grade, 'value') else str(ade.증상_CTCAE_grade)
                severity_counts[grade] = severity_counts.get(grade, 0) + 1
            
            # 아나필락시스 체크
            if ade.증상 and hasattr(ade.증상, '아나필락시스'):
                if ade.증상.아나필락시스 and ade.증상.아나필락시스.발생여부:
                    anaphylaxis_count += 1
        
        # Challenge Test 통계
        for test in record.challenge_tests:
            # 검사 유형 카운트
            if test.검사프로토콜 and test.검사프로토콜.검사유형:
                test_type = test.검사프로토콜.검사유형
                test_type_counts[test_type] = test_type_counts.get(test_type, 0) + 1
            
            # 검사 결과 카운트
            if test.검사결과:
                result = test.검사결과
                if result in test_result_counts:
                    test_result_counts[result] += 1
                else:
                    test_result_counts["기타"] += 1
    
    # 메트릭 표시
    st.subheader("📊 전체 통계")
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        st.metric("전체 레코드", total_records)
    with col2:
        st.metric("전체 ADE", total_ades)
    with col3:
        st.metric("Challenge Test", total_challenge_tests)
    with col4:
        st.metric("🚨 아나필락시스", anaphylaxis_count, 
                 help="아나필락시스 또는 전신성 알레르기 반응이 보고된 케이스")
    with col5:
        st.metric("평균 ADE/레코드", f"{total_ades/total_records:.1f}" if total_records > 0 else "0")
    with col6:
        st.metric("처리 완료", "✅")
    
    # Agent별 통계
    st.subheader("🤖 Agent별 ADE 추출 결과")
    agent_col1, agent_col2 = st.columns(2)
    
    with agent_col1:
        agent1_type = "Simple" if st.session_state.use_simple_agent else "LLM"
        st.info(f"**Agent1 ({agent1_type})**: {agent_counts['agent1']}개 ADE")
    with agent_col2:
        st.info(f"**Agent2 (Coded)**: {agent_counts['agent2']}개 ADE")
    
    # Challenge Test 통계
    if total_challenge_tests > 0:
        st.subheader("🧪 Challenge Test 통계")
        test_col1, test_col2 = st.columns(2)
        
        with test_col1:
            if test_type_counts:
                st.write("**검사 유형별 분포**")
                for test_type, count in test_type_counts.items():
                    st.write(f"- {test_type}: {count}건")
        
        with test_col2:
            st.write("**검사 결과 분포**")
            for result, count in test_result_counts.items():
                if count > 0:
                    st.write(f"- {result}: {count}건")
    
    # 중증도 분포
    if severity_counts:
        st.subheader("⚠️ CTCAE Grade 분포")
        severity_df = pd.DataFrame(
            list(severity_counts.items()),
            columns=['Grade', 'Count']
        ).sort_values('Grade')
        
        st.bar_chart(severity_df.set_index('Grade'))


def display_ade_records(records):
    """ADE 레코드 상세 표시"""
    if not records:
        return
    
    st.subheader("💊 추출된 ADE 상세")
    
    # 필터링 옵션
    col1, col2 = st.columns(2)
    with col1:
        selected_agent = st.selectbox(
            "Agent 선택",
            ["전체", "agent1", "agent2"],
            key="ade_agent_filter"
        )
    with col2:
        selected_grade = st.selectbox(
            "CTCAE Grade",
            ["전체", "0", "1", "2", "3", "4", "5"],
            key="ade_grade_filter"
        )
    
    # 데이터 필터링 및 표시
    filtered_data = []
    for record in records:
        for ade in record.ADEs:
            # Agent 필터
            agent_name = "agent1" if ade.agent_name in ["agent1", "agent1_simple"] else ade.agent_name
            if selected_agent != "전체" and agent_name != selected_agent:
                continue
            
            # Grade 필터
            if selected_grade != "전체":
                grade_value = str(ade.증상_CTCAE_grade.value) if hasattr(ade.증상_CTCAE_grade, 'value') else str(ade.증상_CTCAE_grade) if ade.증상_CTCAE_grade else None
                if grade_value != selected_grade:
                    continue
            
            # 아나필락시스 확인
            has_anaphylaxis = False
            symptom_systems = []
            if ade.증상:
                if hasattr(ade.증상, '아나필락시스') and ade.증상.아나필락시스 and ade.증상.아나필락시스.발생여부:
                    has_anaphylaxis = True
                    symptom_systems.append("🚨아나필락시스")
                
                # 다른 증상 시스템들도 체크
                for system_name in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계"]:
                    if hasattr(ade.증상, system_name):
                        system_obj = getattr(ade.증상, system_name)
                        if system_obj and system_obj.발생여부:
                            symptom_systems.append(system_name)
            
            # 표시용 데이터 생성
            resource_id = record.meta_data.resource_id if hasattr(record.meta_data, 'resource_id') else 'N/A'
            display_row = {
                'Resource ID': resource_id,
                'Agent': agent_name,
                '원인 약물': ade.culprit_drug.drug_name if ade.culprit_drug else "N/A",
                '약물 계열': ade.culprit_drug.drug_system if ade.culprit_drug and ade.culprit_drug.drug_system else "N/A",
                '발생일': ade.증상_발생일 or "N/A",
                '발생 시간': f"{ade.증상_발생시간}분" if ade.증상_발생시간 else "N/A",
                '증상 시스템': ", ".join(symptom_systems) if symptom_systems else "N/A",
                'CTCAE Grade': str(ade.증상_CTCAE_grade.value) if hasattr(ade.증상_CTCAE_grade, 'value') else str(ade.증상_CTCAE_grade) if ade.증상_CTCAE_grade else "N/A",
                '인과성 평가': ade.인과성평가 or "N/A",
                '응급실 방문': "예" if ade.약물치료 and ade.약물치료.응급실_방문여부 else "아니오"
            }
            filtered_data.append(display_row)
    
    if filtered_data:
        df = pd.DataFrame(filtered_data)
        st.dataframe(df, use_container_width=True, height=400)
        
        # CSV 다운로드 버튼
        csv = df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            label="📥 ADE 데이터 다운로드 (CSV)",
            data=csv,
            file_name=f"ade_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("필터 조건에 맞는 ADE 데이터가 없습니다")


def display_challenge_tests(records):
    """Challenge Test 상세 표시"""
    if not records:
        return
    
    # 전체 Challenge Test 수집
    all_tests = []
    for record in records:
        for test in record.challenge_tests:
            resource_id = record.meta_data.resource_id if hasattr(record.meta_data, 'resource_id') else 'N/A'
            test_dict = {
                'Resource ID': resource_id,
                '검사일': test.검사일 or "N/A",
                '검사약물': test.검사약물 or "N/A",
                '검사유형': test.검사프로토콜.검사유형 if test.검사프로토콜 else "N/A",
                '검사결과': test.검사결과 or "N/A",
                '증상 발생시간': f"{test.결과_onset_분}분" if test.결과_onset_분 is not None else "N/A",
                '전처치': test.전처치 or "N/A",
                '상세내용': test.description_detailed or "N/A"
            }
            all_tests.append(test_dict)
    
    if not all_tests:
        st.info("추출된 Challenge Test가 없습니다")
        return
    
    st.subheader("🧪 Challenge Test 상세")
    
    # 필터링 옵션
    col1, col2 = st.columns(2)
    with col1:
        test_types = list(set(t['검사유형'] for t in all_tests if t['검사유형'] != "N/A"))
        test_types = ["전체"] + test_types
        selected_type = st.selectbox("검사 유형", test_types, key="test_type_filter")
    
    with col2:
        test_results = list(set(t['검사결과'] for t in all_tests if t['검사결과'] != "N/A"))
        test_results = ["전체"] + test_results
        selected_result = st.selectbox("검사 결과", test_results, key="test_result_filter")
    
    # 필터링
    filtered_tests = all_tests
    if selected_type != "전체":
        filtered_tests = [t for t in filtered_tests if t['검사유형'] == selected_type]
    if selected_result != "전체":
        filtered_tests = [t for t in filtered_tests if t['검사결과'] == selected_result]
    
    if filtered_tests:
        df = pd.DataFrame(filtered_tests)
        
        # '상세내용' 컬럼을 툴팁으로 처리하기 위해 숨김
        st.dataframe(
            df, 
            use_container_width=True, 
            height=400,
            column_config={
                "상세내용": None 
            },
            # 마우스 오버 시 툴팁으로 상세내용 표시 (Streamlit 최신 버전 기능)
            # 이 기능이 지원되지 않는 경우, 아래 텍스트 영역으로 대체됩니다.
            # on_row_hover={"tooltip": "상세내용"} 
        )

        # 툴팁 기능이 완벽히 지원되지 않을 경우를 대비한 대체 표시
        st.write("상세 내용은 아래 표에서 확인하세요.")
        st.dataframe(df[['Resource ID', '검사약물', '상세내용']], use_container_width=True)

        # CSV 다운로드 버튼
        csv = df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            label="📥 Challenge Test 데이터 다운로드 (CSV)",
            data=csv,
            file_name=f"challenge_test_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("필터 조건에 맞는 Challenge Test가 없습니다")


def export_results(records):
    """결과 내보내기"""
    if not records:
        return
    
    st.subheader("💾 결과 내보내기")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("JSON 출력", use_container_width=True):
            with st.spinner("JSON 파일 생성 중..."):
                # JSON 출력 로직
                output_data = []
                for record in records:
                    # meta_data를 dictionary로 변환
                    if hasattr(record.meta_data, 'dict'):
                        meta_dict = record.meta_data.dict()
                    elif hasattr(record.meta_data, '__dict__'):
                        meta_dict = record.meta_data.__dict__
                    else:
                        meta_dict = {}
                    
                    record_dict = {
                        'meta_data': meta_dict,
                        'ADEs': [ade.dict() if hasattr(ade, 'dict') else {} for ade in record.ADEs],
                        'challenge_tests': [test.dict() if hasattr(test, 'dict') else {} for test in record.challenge_tests]
                    }
                    output_data.append(record_dict)
                
                # JSON 다운로드
                json_str = json.dumps(output_data, ensure_ascii=False, indent=2)
                st.download_button(
                    label="📥 JSON 다운로드",
                    data=json_str,
                    file_name=f"ade_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
                st.success("JSON 파일 생성 완료!")
    
    with col2:
        if st.button("Excel 출력", use_container_width=True):
            with st.spinner("Excel 파일 생성 중..."):
                try:
                    # ADE 데이터프레임
                    ade_data = []
                    for record in records:
                        resource_id = record.meta_data.resource_id if hasattr(record.meta_data, 'resource_id') else 'N/A'
                        for ade in record.ADEs:
                            ade_row = {
                                'Resource ID': resource_id,
                                'Agent': ade.agent_name,
                                '원인 약물': ade.culprit_drug.drug_name if ade.culprit_drug else "N/A",
                                '발생일': ade.증상_발생일,
                                'CTCAE Grade': str(ade.증상_CTCAE_grade.value) if hasattr(ade.증상_CTCAE_grade, 'value') else str(ade.증상_CTCAE_grade) if ade.증상_CTCAE_grade else "N/A",
                                '인과성 평가': ade.인과성평가
                            }
                            ade_data.append(ade_row)
                    
                    # Challenge Test 데이터프레임
                    test_data = []
                    for record in records:
                        resource_id = record.meta_data.resource_id if hasattr(record.meta_data, 'resource_id') else 'N/A'
                        for test in record.challenge_tests:
                            test_row = {
                                'Resource ID': resource_id,
                                '검사일': test.검사일,
                                '검사약물': test.검사약물,
                                '검사유형': test.검사프로토콜.검사유형 if test.검사프로토콜 else "N/A",
                                '검사결과': test.검사결과
                            }
                            test_data.append(test_row)
                    
                    # Excel 파일 생성
                    output_file = Path(settings.output_dir) / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                        if ade_data:
                            pd.DataFrame(ade_data).to_excel(writer, sheet_name='ADE', index=False)
                        if test_data:
                            pd.DataFrame(test_data).to_excel(writer, sheet_name='Challenge Tests', index=False)
                    
                    st.success(f"Excel 파일 생성 완료: {output_file}")
                    
                except Exception as e:
                    st.error(f"Excel 파일 생성 실패: {e}")
    
    with col3:
        if st.button("통합 보고서", use_container_width=True):
            st.info("통합 보고서 기능은 준비 중입니다")


def main():
    """메인 함수"""
    init_session_state()
    
    # 헤더
    st.title("💊 FHIR AllergyIntolerance ADE & Challenge Test 추출 시스템")
    st.markdown("""
    HL7 FHIR AllergyIntolerance 리소스에서 약물부작용 정보와 Challenge Test 정보를 추출합니다.
    
    **✨ 새로운 기능:**
    - 고도화된 프롬프트 기반 ADE 추출
    - Challenge Test (확진검사) 정보 자동 추출
    - API 키 없이 사용 가능한 Simple Agent 옵션
    """)
    
    # 사이드바
    with st.sidebar:
        st.header("⚙️ 설정")
        
        # Agent 선택
        agent_type = st.radio(
            "Agent 타입 선택",
            ["LLM Agent (고급)", "Simple Agent (기본)"],
            help="LLM Agent는 OpenAI API 키가 필요하지만 더 정확합니다.\nSimple Agent는 API 키 없이 규칙 기반으로 작동합니다."
        )
        
        if agent_type == "LLM Agent (고급)":
            # GPT 모델 선택
            available_models = ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-4", "gpt-4.5", "gpt-3.5-turbo-16k", "gpt-3.5-turbo", "gpt-5"]
            selected_model = st.selectbox(
                "GPT 모델 선택",
                available_models,
                index=0,  # 기본값: gpt-4o-mini
                help="사용할 GPT 모델을 선택하세요. 상위 모델일수록 정확도가 높지만 비용도 높습니다."
            )
            
            # 여러 API 키 입력 섹션
            st.subheader("API 키 설정")
            
            # 메인 API 키
            api_key = st.text_input(
                "메인 OpenAI API Key",
                type="password",
                help="메인 OpenAI API 키를 입력하세요"
            )
            
            # 추가 API 키
            with st.expander("추가 API 키 입력 (선택사항)", expanded=False):
                st.info("병렬 처리 시 여러 API 키를 순환하며 사용합니다.")
                
                num_additional_keys = st.number_input(
                    "추가 API 키 개수",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1
                )
                
                additional_keys = []
                for i in range(num_additional_keys):
                    key = st.text_input(
                        f"API Key {i+2}",
                        type="password",
                        key=f"api_key_{i+2}"
                    )
                    if key:
                        additional_keys.append(key)
                
                if additional_keys:
                    st.info(f"✔️ {len(additional_keys)}개의 추가 API 키가 입력되었습니다.")
            
            if api_key:
                all_keys = [api_key] + additional_keys if additional_keys else [api_key]
                
                if st.button("API 키 및 모델 설정"):
                    if create_processor(api_key, use_simple=False, model=selected_model, 
                                      api_keys=all_keys):
                        st.success(f"✅ LLM Agent 설정 완료")
                        st.success(f"📋 모델: {selected_model}")
                        st.success(f"🔑 API 키: {len(all_keys)}개")
        else:
            if st.button("Simple Agent 활성화"):
                if create_processor(use_simple=True):
                    st.success("✅ Simple Agent 활성화 (API 키 불필요)")
        
        st.divider()
        
        # 처리 옵션
        st.subheader("처리 옵션")
        parallel_processing = st.checkbox(
            "병렬 처리 활성화",
            value=True,
            help="여러 Agent를 동시에 실행합니다 (LLM Agent만 해당)",
            disabled=(agent_type == "Simple Agent (기본)")
        )
        
        st.divider()
        
        # 정보
        st.info("""
        **Agent 설명**
        - **Agent1**: Description 텍스트 분석
          - LLM: GPT 기반 고급 분석
          - Simple: 규칙 기반 분석
        - **Agent2**: 코딩된 값 추출
        - **Challenge Test**: 확진검사 정보 추출
        
        **검사 유형**
        - SPT: 피부단자검사
        - IDT: 피내반응검사
        - 경구/정맥 유발검사
        - 패치테스트
        """)
    
    # 메인 영역
    tabs = st.tabs(["📤 파일 업로드", "📊 결과 분석", "🧪 Challenge Tests", "💾 내보내기"])
    
    with tabs[0]:
        st.header("FHIR Bundle 파일 업로드")
        
        uploaded_file = st.file_uploader(
            "JSON 파일을 선택하세요",
            type=['json'],
            help="HL7 FHIR Bundle 또는 AllergyIntolerance 리소스 JSON 파일"
        )
        
        if uploaded_file:
            st.success(f"✅ 파일 업로드 완료: {uploaded_file.name}")
            
            # 파일 미리보기
            with st.expander("파일 미리보기"):
                try:
                    data = json.loads(uploaded_file.getvalue())
                    st.json(data, expanded=False)
                except:
                    st.error("JSON 파일 파싱 실패")
            
            # 처리 버튼
            if st.button("🚀 처리 시작", type="primary", use_container_width=True):
                if st.session_state.use_simple_agent:
                    records = process_file_simple(uploaded_file)
                else:
                    records = process_file_llm(uploaded_file, parallel_processing)
                    
                    # 토큰 사용량 표시 (LLM Agent 사용 시)
                    if records and hasattr(st.session_state.processor, 'agent1'):
                        usage_report = st.session_state.processor.agent1.get_token_usage_report()
                        display_token_usage(usage_report)
                
                if records:
                    st.session_state.processed_records = records
                    st.success(f"✅ 처리 완료! {len(records)}개 레코드 추출")
                    st.balloons()
    
    with tabs[1]:
        st.header("처리 결과 분석")
        
        if st.session_state.processed_records:
            display_summary(st.session_state.processed_records)
            st.divider()
            display_ade_records(st.session_state.processed_records)
        else:
            st.info("먼저 파일을 업로드하고 처리해주세요")
    
    with tabs[2]:
        st.header("Challenge Test 결과")
        
        if st.session_state.processed_records:
            display_challenge_tests(st.session_state.processed_records)
        else:
            st.info("먼저 파일을 업로드하고 처리해주세요")
    
    with tabs[3]:
        st.header("결과 내보내기")
        
        if st.session_state.processed_records:
            export_results(st.session_state.processed_records)
            
            # 출력 디렉토리 정보
            st.divider()
            st.info(f"📂 출력 디렉토리: {settings.output_dir}")
        else:
            st.info("먼저 파일을 처리해주세요")


if __name__ == "__main__":
    main()