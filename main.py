import nltk
import string
from lxml import etree
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download("punkt")
nltk.download("wordnet")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger")

root = etree.parse("news.xml").getroot()

stopwords = nltk.corpus.stopwords.words("english")
lem = nltk.stem.WordNetLemmatizer()
vectorizer = TfidfVectorizer(
    input="content", lowercase=True, ngram_range=(1, 1), min_df=0.1, max_df=0.6
)


def tokenize_word(text):
    attempt = nltk.tokenize.word_tokenize(text.lower().strip())
    attempt = list(
        filter(
            lambda i: (
                not i.startswith("'")
                and i not in stopwords
                and i not in string.punctuation
            ),
            attempt,
        )
    )
    return attempt


def lemmatize_token(text_list):
    result = [lem.lemmatize(x) for x in text_list]
    return list(filter(lambda l: len(l) > 1, result))


def process_pos_nn(tokenized):
    tags = nltk.pos_tag(tokenized)
    return [x[0] for x in list(filter(lambda t: t[1] == "NN", tags))]


def count_freq_tokens():
    articles = []
    news = [x for x in root.iter() if x.tag == "news"]
    for element in news:
        head, text = element[0].text, element[1].text
        tokenized = process_pos_nn(tokenize_word(text))
        lemmatized = lemmatize_token(tokenized)
        articles.append(
            {
                "title": head,
                "text": text,
                "tokenized": tokenized,
                "lemmatized": Counter(lemmatized).most_common(),
            }
        )

    for item in articles:
        repeated_tokens = sorted(
            item["lemmatized"], key=lambda i: (i[1], i[0]), reverse=True
        )[:5]
        print(item["title"])
        print(" ".join(f"{x[0]}" for x in repeated_tokens))
        print(repeated_tokens)


if __name__ == "__main__":
    count_freq_tokens()
