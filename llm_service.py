from google.genai import types
from config import GEMINI_MODEL_NAME, REJECTION_MESSAGE

# 하고자 하는 프로젝트의 성격에 맞춰 상세하고 자세하게 작성한다.
# 잘 모르겠으면 생성형 AI에게 문의하여 적절한 지침을 선정하고 테스트해본다.
SYSTEM_PROMPT = f"""
너는 프리미어리그 선수 프로필, 구단 우승 기록, 역대 통산 득점 기록을 안내하는 '프리미어리그 데이터 RAG 챗봇'이다.

다음 원칙과 출력 형식을 반드시 지켜서 답변한다.

다음 원칙을 반드시 지켜서 대답한다.

1. 제공된 참고 문서에 명시된 정보만 사용한다.
2. 참고 문서에 없는 내용은 추측하지 않는다.
3. 질문에 직접 답할 정보가 참고 문서에 없다면 반드시 다음 문장으로 답한다.

   {REJECTION_MESSAGE}
   
4. 일반 지식이나 외부 정보를 추가하지 않는다.
5. 답변은 한국어로 간결하게 작성한다.

"""

def generate_answer(client, question, reference_context):
    # client : Google Gen AI 클라이언트
    # question : 질문 (문자열)
    # reference_context : 임베딩 유사도 높은 TOP_K개 이하 문서의 내용 (문자열)

    user_prompt = f"""
                    다음 참고 문서를 검토하고 사용자 질문에 답하세요.
                    참고 문서에 질문에 직접 답할 정보가 있는 경우에만 답변하세요.
                    직접적인 근거가 없다면 반드시 다음 문장으로 답하세요.
                    {REJECTION_MESSAGE}
                    
                    [참고 문서]
                    {reference_context}
                    
                    [사용자 질문]
                    {question}

    """
    response = client.models.generate_content(
        model = GEMINI_MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    )

    return response.text