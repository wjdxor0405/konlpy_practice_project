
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
tokens = okt.morphs(clean_text)
result = [word for word in tokens if word not in stopwords]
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
plt.title("워드클라우드", fontsize=10)
# 그래프를 출력합니다.
plt.show()

# --------------------------------
# 상위 20개 단어 시각화
# --------------------------------
# 상위 20개 단어를 출력
print("\n상위 단어:")
print(word_freq_seq.head(20))

# --------------------------------
# 결과 분석 보고서 작성
# --------------------------------
#워드 클라우드 : wordcloud.png

# 상위 20 단어:
# 군집       85
# 데이터      85
# 점        58
# 은        43
# 는        40
# 이다       40
# 중심       39
# 거리       36
# 클러스터링    32
# 페이지      31
# 학습       26
# 분석       21
# 도        20
# 적        20
# 화        20
# 계산       19
# 비지       18
# 한다       18
# 알고리즘     16
# 특성       16
# dtype: int64
