import json
import math

from google import genai
from google.genai import types

from config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, EMD_PATH

# 웹페이지에서 입력받은 질문에 과업을 의미하는 task를 붙여서 의도를 명확하게 한다.
def prepare_question_for_embedding(question):
    return f"task: question answering | query: {question}"

# 지식에 담겨있는 문서에서 title과 content만 추출하여 문자열로 만듦
# 실제 서비스에서는 중요한 정보를 선별하여 만드는 방식도 있고,
#  -> 보다 정확할 수 있으나, 선별하지 않은 정보에는 답할 수가 없다.
# 문서 전체를 넣는 것도 방법이다.
#  -> 다양한 질문에 대답을 할 수 있겠으나 정확도가 떨어질 수 있다.
def prepare_document_for_embedding(document):
    title = document.get("title", "none")
    content = document["content"]
    return f"title: {title} | text: {content}"

# 임의의 text(질문, 지식의 문서도 될 수 있음)를 임베딩 벡터로 변환
def create_embedding(client, text):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL_NAME, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION)
    )
    embedding = result.embeddings[0].values
    return embedding

# return값에 해당하는 doc_index는
# prepare_document_for_embedding에서 추출한 특정 지식의 특정 내용과
# 그것을 EMBEDDING_MODEL로 임베딩한 벡터의 정보가 들어가 있다.
# 여러 개의 문서(docs)를 받아 각 문서의 임베딩 벡터를 생성하고 검색용 인덱스 리스트를 만드는 함수
def create_document_index(client, docs):
    # 완성된 딕셔너리들을 담을 리스트 초기화
    doc_index = []
    print("\n===  임베딩 생성 ===")
    for index, doc in enumerate(docs, start=1):
        doc_id = (doc.get("id") or doc.get("name")
                or doc.get("club") or f"pl-{index:03d}")
        # 'title'>'name'>'club' 순으로 찾고, 없으면 제목 없음 표시
        title =  (doc.get("title") or doc.get("name")
                 or doc.get("club") or "(제목 없음)")
        # json문서에서 임베딩에 활용할 텍스트들을 조합해 하나의 문자열로 가공
        doc_text = prepare_document_for_embedding(doc)
        # 현재 몇 번째 문서를 처리 중인지 진행 상황과 id, 제목을 출력
        print(f"{index}/{len(docs)} {doc_id} / {title}")
        # Gemini 임베딩 api를 호출해 문서 텍스트doc_text를  변환
        doc_embedding = create_embedding(client, doc_text)
        # document와 생성된 embedding를 한 쌍으로 묶어 리스트에 추가
        doc_index.append(
            {"document": doc, "embedding": doc_embedding}
        )
    print("\n=== 문서 임베딩 생성 완료 ===")
    # 모든 문서의 임베딩이 담긴 인덱스 리스트 반환
    return doc_index

# doc_index를 파일로 저장한다
def save_document_index(doc_index):
    index_data = {
        "embedding_model" : EMBEDDING_MODEL_NAME,
        "embedding_dimension" : EMBEDDING_DIMENSION,
        "item" : doc_index
    }

    with open(EMD_PATH, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False)

    print("임베딩 인덱스를 저장했습니다. ", EMD_PATH)

# 지식을 임베딩 벡터로 표현한 json을 불러오기
def load_saved_index():
    with open(EMD_PATH, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    return index_data

def load_or_create_doc_index(client, docs):
    if EMD_PATH.exists(): # 임베딩 벡터 파일이 있는경우
        print("저장된 임베딩 인덱스를 발견했습니다.")
        index_data = load_saved_index()
        # 현재 소스코드의 EMBEDDING_MODEL_NAME이나 EMBEDDING_DIMENSION이 다를경우
        # 사용자에게 경고를 주거나, 다시 생성할 수 있다.
        return index_data["item"]
    doc_index = create_document_index(client, docs)
    save_document_index(doc_index)
    return doc_index