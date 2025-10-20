"""
Agent3: 약물 확진검사(Challenge Test) 정보 추출 전용 모듈
이전 버전의 기능을 대체하여 Challenge Test 정보만 처리
"""

from typing import List, Dict, Optional, Any
from loguru import logger

from ..models import (
    AllergyIntolerance, ChallengeTest, ChallengeTestProtocol
)


class Agent3Test:
    """
    약물 확진검사 정보 추출 전용 Agent
    
    이 모듈은 이전 버전과 달리 오직 Challenge Test 정보만을 처리합니다.
    ADE 추출은 agent1_llm.py와 agent1_simple.py에서 처리됩니다.
    """
    
    def __init__(self):
        """Agent3 초기화"""
        logger.info("Agent3 Challenge Test 전용 모듈 초기화 완료")
    
    def process_allergy(self, allergy: AllergyIntolerance) -> List[ChallengeTest]:
        """
        AllergyIntolerance 리소스에서 Challenge Test 정보 추출
        
        Args:
            allergy: AllergyIntolerance 객체
            
        Returns:
            추출된 ChallengeTest 목록
        """
        # 이 기능은 이제 agent1_llm.py와 agent1_simple.py에서 처리됩니다
        # 하위 호환성을 위해 빈 리스트를 반환
        logger.warning(
            "Agent3Test.process_allergy()는 더 이상 사용되지 않습니다. "
            "Challenge Test 추출은 agent1_llm 또는 agent1_simple을 사용하세요."
        )
        return []
    
    def process_batch(self, allergies: List[AllergyIntolerance]) -> Dict[str, List[ChallengeTest]]:
        """
        여러 AllergyIntolerance 배치 처리
        
        Args:
            allergies: AllergyIntolerance 목록
            
        Returns:
            리소스 ID별 ChallengeTest 목록
        """
        # 이 기능은 이제 agent1_llm.py와 agent1_simple.py에서 처리됩니다
        # 하위 호환성을 위해 빈 딕셔너리를 반환
        logger.warning(
            "Agent3Test.process_batch()는 더 이상 사용되지 않습니다. "
            "Challenge Test 추출은 agent1_llm 또는 agent1_simple을 사용하세요."
        )
        results = {}
        for allergy in allergies:
            results[allergy.id] = []
        return results


# 하위 호환성을 위한 별칭
class Agent3Challenge(Agent3Test):
    """Agent3Test의 별칭 (하위 호환성 유지)"""
    pass


def extract_challenge_tests_from_description(description: str) -> List[ChallengeTest]:
    """
    설명 텍스트에서 Challenge Test 정보를 추출하는 독립 함수
    
    이 함수는 agent1_llm._extract_challenge_tests() 또는 
    agent1_simple._extract_challenge_tests_simple()을 사용해야 합니다.
    
    Args:
        description: 설명 텍스트
        
    Returns:
        추출된 ChallengeTest 목록
    """
    logger.warning(
        "extract_challenge_tests_from_description()는 더 이상 사용되지 않습니다. "
        "agent1_llm._extract_challenge_tests() 또는 "
        "agent1_simple._extract_challenge_tests_simple()을 사용하세요."
    )
    return []


# 주요 변경사항 안내
__doc__ += """

## 중요 변경사항

이 모듈은 더 이상 직접적으로 Challenge Test를 추출하지 않습니다.
대신 다음 모듈들을 사용하세요:

1. **agent1_llm.py**: 
   - LLM 기반 Challenge Test 추출
   - _extract_challenge_tests() 메서드 사용
   - 고도화된 프롬프트 기반 추출

2. **agent1_simple.py**: 
   - 규칙 기반 Challenge Test 추출
   - _extract_challenge_tests_simple() 메서드 사용
   - API 키 없이 사용 가능

### 마이그레이션 가이드

기존 코드:
```python
from agents.agent3_test import Agent3Test
agent3 = Agent3Test()
challenge_tests = agent3.process_allergy(allergy)
```

새 코드 (LLM 버전):
```python
from agents.agent1_llm import Agent1LLM
agent1 = Agent1LLM(api_key="your_key")
ade_list, challenge_tests = agent1.process_allergy(allergy)
```

새 코드 (Simple 버전):
```python
from agents.agent1_simple import Agent1Simple
agent1 = Agent1Simple()
ade_list, challenge_tests = agent1.process_allergy(allergy)
```

### Challenge Test 모델 구조

```python
class ChallengeTest(BaseModel):
    검사일: Optional[str]  # YYYY-MM-DD
    검사장소: Optional[str]  # 병원명
    검사약물: Optional[str]  # 약물명
    검사약물_ATC코드: Optional[str]  # ATC 코드
    검사프로토콜: Optional[ChallengeTestProtocol]
    검사결과: Optional[str]  # 양성/음성/equivocal/기타
    결과_onset_분: Optional[int]  # 증상 발생까지 시간(분)
    결과_증상: Optional[str]  # 관찰된 증상
    전처치: Optional[str]  # 검사 전 투여한 약물
    비고: Optional[str]  # 추가 정보
```

### 지원되는 검사 유형
- SPT (Skin Prick Test): 피부단자검사
- IDT (Intradermal Test): 피내반응검사
- 경구유발검사 (Oral Challenge)
- 정맥유발검사 (IV Challenge)
- 패치테스트 (Patch Test)
"""