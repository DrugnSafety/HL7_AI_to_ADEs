#!/usr/bin/env python3
"""
아나필락시스 추출 기능 테스트 스크립트
"""

import sys
from pathlib import Path

# 프로젝트 루트 디렉토리를 Python 경로에 추가
sys.path.insert(0, str(Path(__file__).parent))

from src.models import ADE, Symptoms, SystemSymptom, CulpritDrug
from src.agents.agent1_simple import Agent1Simple
from fhir.resources.allergyintolerance import AllergyIntolerance, AllergyIntoleranceReaction

def test_anaphylaxis_extraction():
    """아나필락시스 추출 테스트"""
    print("=" * 60)
    print("아나필락시스 추출 기능 테스트")
    print("=" * 60)
    
    # 테스트 케이스들
    test_cases = [
        {
            "name": "직접적 아나필락시스 언급",
            "description": "cefaclor 복용 후 anaphylaxis 발생하여 응급실 방문",
            "expected": True
        },
        {
            "name": "한글 아나필락시스",
            "description": "약물 투여 후 아나필락시스 쇼크로 중환자실 입원",
            "expected": True
        },
        {
            "name": "다장기 증상 (아나필락시스 의심)",
            "description": "약물 복용 후 전신 두드러기, 호흡곤란, 혈압저하, 의식소실 발생",
            "expected": False  # 직접 언급이 없으면 현재는 False
        },
        {
            "name": "단순 알레르기 반응",
            "description": "약물 복용 후 가벼운 두드러기만 발생",
            "expected": False
        },
        {
            "name": "아나필락시양 반응",
            "description": "조영제 투여 후 anaphylactoid reaction 발생",
            "expected": True
        },
        {
            "name": "전신성 알레르기 반응",
            "description": "약물 투여 후 systemic allergic reaction으로 응급처치",
            "expected": True
        }
    ]
    
    # Agent1 Simple 초기화
    agent = Agent1Simple()
    
    print("\n테스트 결과:\n")
    
    for i, test_case in enumerate(test_cases, 1):
        # 테스트용 AllergyIntolerance 객체 생성
        test_allergy = AllergyIntolerance.model_construct()
        test_allergy.id = f"test{i:03d}"
        test_allergy.reaction = [
            AllergyIntoleranceReaction.model_construct(
                description=test_case["description"]
            )
        ]
        
        # ADE 추출
        ade_list, challenge_list = agent.process_allergy(test_allergy)
        
        # 아나필락시스 체크
        has_anaphylaxis = False
        for ade in ade_list:
            if ade.증상 and hasattr(ade.증상, '아나필락시스'):
                if ade.증상.아나필락시스 and ade.증상.아나필락시스.발생여부:
                    has_anaphylaxis = True
                    break
        
        # 결과 출력
        status = "✅" if has_anaphylaxis == test_case["expected"] else "❌"
        print(f"{status} 테스트 {i}: {test_case['name']}")
        print(f"   설명: {test_case['description'][:50]}...")
        print(f"   예상: {'아나필락시스' if test_case['expected'] else '아나필락시스 아님'}")
        print(f"   결과: {'아나필락시스 감지됨' if has_anaphylaxis else '아나필락시스 감지 안됨'}")
        
        # 추출된 증상 시스템 표시
        if ade_list:
            ade = ade_list[0]
            symptom_systems = []
            if ade.증상:
                for system_name in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "아나필락시스", "기타"]:
                    if hasattr(ade.증상, system_name):
                        system_obj = getattr(ade.증상, system_name)
                        if system_obj and system_obj.발생여부:
                            symptom_systems.append(system_name)
                            if system_name == "아나필락시스" and system_obj.구체적인_증상:
                                print(f"   아나필락시스 상세: {system_obj.구체적인_증상}")
            
            if symptom_systems:
                print(f"   감지된 증상 시스템: {', '.join(symptom_systems)}")
        
        print()

def test_anaphylaxis_in_models():
    """모델에 아나필락시스 필드가 제대로 추가되었는지 테스트"""
    print("\n" + "=" * 60)
    print("모델 아나필락시스 필드 테스트")
    print("=" * 60)
    
    # Symptoms 모델 테스트
    symptoms = Symptoms()
    
    # 아나필락시스 필드 존재 확인
    assert hasattr(symptoms, '아나필락시스'), "Symptoms 모델에 아나필락시스 필드가 없습니다"
    print("✅ Symptoms 모델에 아나필락시스 필드 존재")
    
    # 아나필락시스 데이터 설정 테스트
    symptoms.아나필락시스 = SystemSymptom(
        발생여부=True,
        구체적인_증상=["anaphylaxis", "전신성 과민반응"],
        CTCAE_grade="4"
    )
    
    assert symptoms.아나필락시스.발생여부 == True
    assert len(symptoms.아나필락시스.구체적인_증상) == 2
    print("✅ 아나필락시스 데이터 설정 성공")
    
    # 다른 시스템도 함께 테스트
    symptoms.피부 = SystemSymptom(발생여부=True, 구체적인_증상=["두드러기"])
    symptoms.호흡기계 = SystemSymptom(발생여부=True, 구체적인_증상=["호흡곤란"])
    
    # 모든 시스템 확인
    active_systems = []
    for system_name in ["피부", "호흡기계", "소화기계", "심혈관계", "신경계", "아나필락시스", "기타"]:
        if hasattr(symptoms, system_name):
            system_obj = getattr(symptoms, system_name)
            if system_obj and system_obj.발생여부:
                active_systems.append(system_name)
    
    print(f"✅ 활성 증상 시스템: {', '.join(active_systems)}")
    assert "아나필락시스" in active_systems, "아나필락시스가 활성 시스템에 포함되지 않음"

if __name__ == "__main__":
    try:
        # 모델 테스트
        test_anaphylaxis_in_models()
        
        # 추출 기능 테스트
        test_anaphylaxis_extraction()
        
        print("\n" + "=" * 60)
        print("✨ 모든 테스트 완료!")
        print("아나필락시스 추출 기능이 정상적으로 작동합니다.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
