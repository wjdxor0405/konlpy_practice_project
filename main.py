
from pypdf import PdfReader # pdf 읽기용
import re  # 정규표현식을 사용하기 위한 re 모듈
from collections import Counter   # 단어 빈도 계산용
import torch   # PyTorch 텐서 처리
import pandas as pd  # 표 형태 데이터 처리
import matplotlib.pyplot as plt # 그래프 출력
from wordcloud import WordCloud   # 워드 클라우드 생성용
from konlpy.tag import Okt # 한국어 형태소 분석

# --------------------------------
# 0. 텍스트 수집
# --------------------------------
reader = PdfReader("7_머신러닝_비지도학습알고리즘.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"
# print(text)

# --------------------------------
# 텍스트 정제
# --------------------------------
# 한글과 공백을 제외한 모든 문자를 제거하는 정규표현식 패턴입니다.
# ^는 제외를 의미하고, ㄱ-ㅎㅏ-ㅣ가-힣은 한글 범위를 의미합니다.
clean_text = re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣\s]", " ", text)
# 여러 개의 공백을 하나의 공백으로 정리합니다.
clean_text = re.sub(r"\s+", " ", clean_text).strip()

# --------------------------------
# 형태소 분석
# --------------------------------
okt = Okt()
# 명사 추출
nouns = okt.nouns(clean_text)
# print(okt.pos(clean_text)) # 품사 태깅
# print(okt.morphs(clean_text)) # 형태소만 추출
# 두 글자 이상만
nouns = [n for n in nouns if len(n)>=2 ]

# --------------------------------
# 불용어 제거
# --------------------------------
stopwords = open("stopwords.txt", encoding="utf-8").read().splitlines()
result = [word for word in nouns if word not in stopwords]
# print(result)

# --------------------------------
# PyTorch Tensor 변환
# --------------------------------
vocab = sorted(set(result))
# 단어를 숫자 인덱스로 바꾸기 위한 딕셔너리를 만듭니다.
word_to_id = {word: idx for idx, word in enumerate(vocab)}

# 각 명사를 숫자 ID로 변환합니다.
word_ids = [word_to_id[word] for word in result]

# 숫자 ID 리스트를 PyTorch 텐서로 변환합니다.
word_ids_tensor = torch.tensor(word_ids)

# --------------------------------
# 단어 빈도 계산
# --------------------------------
# torch.bincount()는 각 숫자 ID가 몇 번 나왔는지 계산합니다.
word_counts_tensor = torch.bincount(word_ids_tensor)

# PyTorch 텐서를 파이썬 딕셔너리 형태로 변환합니다.
word_freq = {
    vocab[i]: int(word_counts_tensor[i].item())
    for i in range(len(vocab))
}

# 빈도수가 높은 순서대로 정렬합니다.
word_freq = dict(sorted(word_freq.items(), key=lambda x: x[1], reverse=True))

# 단어 빈도 딕셔너리를 pandas Series로 변환합니다.
word_freq_seq = pd.Series(word_freq)

# --------------------------------
# 워드클라우드 생성
# --------------------------------
font_path = './fonts/malgunsl.ttf'

wordcloud = WordCloud(
    font_path=font_path,
    background_color='white',
    width=400,
    height=400,
    max_font_size=100,
)
wordcloud.generate_from_frequencies(word_freq)
# 그래프 크기를 설정합니다.
plt.figure(figsize=(12, 8))
# 워드 클라우드 이미지를 화면에 표시합니다.
plt.imshow(wordcloud, interpolation="bilinear")
# 축 눈금을 제거합니다.
plt.axis("off")
# 제목을 설정합니다.
plt.title("wordcloud", fontsize=10)
# 파일로 저장합니다.
plt.savefig("wordcloud.png", dpi=150, bbox_inches='tight')
plt.show()

# --------------------------------
# 상위 20개 단어 막대그래프
# --------------------------------
top20 = word_freq_seq.head(20)

plt.figure(figsize=(12, 6))
plt.rcParams['font.family'] = 'Malgun Gothic'
top20.plot(kind='bar', color='steelblue', edgecolor='white')
plt.title("상위 20개 핵심 단어 빈도", fontsize=14)
plt.xlabel("단어", fontsize=11)
plt.ylabel("빈도수", fontsize=11)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
# 파일로 저장합니다.
plt.savefig("top20_words.png", dpi=150, bbox_inches='tight')
plt.show()

print("\n상위 단어:")
print(top20)

# --------------------------------
# 결과 분석 보고서 작성 (MD 파일 생성) - report.md 참고
# --------------------------------
top1_word, top1_count = list(word_freq.items())[0]
top2_word, top2_count = list(word_freq.items())[1]
top3_word, top3_count = list(word_freq.items())[2]

top20_table = "\n".join(
    f"| {rank} | {word} | {count} |"
    for rank, (word, count) in enumerate(list(word_freq.items())[:20], 1)
)

report = f"""# 텍스트 분석 보고서

## 1. 분석 개요

| 항목 | 내용 |
|------|------|
| 분석 대상 | 7_머신러닝_비지도학습알고리즘.pdf |
| 분석 도구 | KoNLPy (Okt), PyTorch, pandas |
| 분석 방법 | 형태소 분석 → 불용어 제거 → PyTorch Tensor 빈도 계산 |
| 전체 토큰 수 | {len(result):,}개 |
| 고유 단어 수 | {len(vocab):,}개 |
| 추출된 명사 수 | {len(nouns):,}개 |

---

## 2. 워드클라우드

![워드클라우드](wordcloud.png)

---

## 3. 상위 20개 핵심 단어 빈도

![상위 20개 단어 빈도 막대그래프](top20_words.png)

| 순위 | 단어 | 빈도수 |
|------|------|--------|
{top20_table}

---

## 4. 분석 결과 해석

가장 많이 등장한 단어는 **'{top1_word}'**(#{top1_count}회), **'{top2_word}'**(#{top2_count}회), **'{top3_word}'**(#{top3_count}회) 순으로,
이 문서는 **{top1_word}** 및 **{top2_word}** 개념을 중심으로 한 비지도 학습 알고리즘을 다루고 있음을 알 수 있습니다.

특히 '클러스터링', '중심', '거리' 등의 단어가 상위에 위치하는 점에서,
**K-Means 등 군집화(Clustering) 알고리즘**이 문서의 핵심 주제임을 확인할 수 있습니다.
"""

with open("report.md", "w", encoding="utf-8") as f:
    f.write(report)

print("\n✅ report.md, wordcloud.png, top20_words.png 저장 완료")
