# konlpy_practice_project

KoNLPy를 활용한 한국어 텍스트 분석 프로젝트입니다.
PDF 문서에서 텍스트를 추출하고, 형태소 분석 및 단어 빈도 시각화를 수행합니다.

## 실행 환경 설정

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## 실행

```bash
python main.py
```

실행 후 생성되는 파일:
- `wordcloud.png` — 워드클라우드 이미지
- `top20_words.png` — 상위 20개 단어 빈도 막대그래프
- `report.md` — 분석 결과 보고서

## 분석 결과

[report.md](report.md) 참고
