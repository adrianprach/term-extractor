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
    return [x[0] for x in list(filter(lambda t: t[1] in ["NN"], tags))]


def count_freq_tokens():
    articles = []
    news = [x for x in root.iter() if x.tag == "news"]

    for index, element in enumerate(news):
        head, text = element[0].text, element[1].text
        tokenized = tokenize_word(text)
        lemmatized = process_pos_nn(lemmatize_token(tokenized))
        articles.append(
            {
                "title": head,
                "text": text,
                "tokenized": tokenized,
                "lemmatized": lemmatized,
                "lemmatized_common": Counter(lemmatized).most_common(),
            }
        )
    vectorizer = TfidfVectorizer(
        input="content", lowercase=True, ngram_range=(1, 1), min_df=0.1, max_df=0.6
    )
    content = list(" ".join(ele["lemmatized"]) for ele in articles)
    matrix = vectorizer.fit_transform(content)
    terms = vectorizer.get_feature_names_out()

    for index, item in enumerate(articles):
        repeated_tokens = sorted(
            item["lemmatized_common"], key=lambda i: (i[1], i[0]), reverse=True
        )[:5]
        print(f'{item["title"]}:')
        # print(" ".join(f"{x[0]}" for x in repeated_tokens))
        doc = matrix[index].toarray()
        scores = [
            (doc[j][k], terms[k]) for j in range(len(doc)) for k in range(len(doc[j]))
        ]
        scores = sorted(scores, key=lambda tup: (-tup[0], tup[1]))
        print(" ".join(f"{tup[1]}" for tup in scores[:5]))
        # print(" ".join(f"{tup[1]} ({tup[0]:.2f})" for tup in scores[:15]))
        print("")


if __name__ == "__main__":
    count_freq_tokens()
