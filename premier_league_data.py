import os
import csv
import json

# 현재 실행 파일의 디렉터리 경로를 기준으로 입력(CSV) 및 출력(JSON) 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "raw_data.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "premier_league_data.json")


def convert_csv_to_json():

    # UTF-8-SIG 인코딩으로 CSV 파일을 열어 각 행을 딕셔너리 리스트로 변환
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        dataset = list(csv.DictReader(f))

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"[완료] 총 {len(dataset)}건 변환 저장 완료")


if __name__ == "__main__":
    # 스크립트 직접 실행 시 CSV-JSON 변환 함수 호출
    convert_csv_to_json()