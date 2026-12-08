import nltk
from lxml import etree
from collections import Counter

nltk.download("punkt")
root = etree.parse("news.xml").getroot()


def count_freq_tokens():
    article = dict()
    news = [x for x in root.iter() if x.tag == 'news']
    for element in news:
        head, text = element[0].text, element[1].text
        result = nltk.tokenize.word_tokenize(text.lower().strip())
        article[head] = Counter(result).most_common(100)

    for art, tok_freq in article.items():
        print(art)
        repeated_tokens = sorted(tok_freq, key=lambda i: (i[1], i[0]), reverse=True)[:5]
        print(" ".join(f"{x[0]}" for x in repeated_tokens))
        print()

if __name__ == "__main__":
    count_freq_tokens()
