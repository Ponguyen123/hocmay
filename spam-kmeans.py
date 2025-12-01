import math
import random
import string
import glob
import re
from google.colab import drive

drive.mount('/content/drive')

def load_emails_from_folder(folder_path):
    files = glob.glob(folder_path + "*.txt")
    emails = []
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                emails.append(content)
    return emails

def clean_text(text):
    text = text.lower()
    for c in string.punctuation:
        text = text.replace(c, " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()

def compute_tf(words):
    tf = {}
    total = len(words) if len(words) > 0 else 1
    for w in words:
        tf[w] = tf.get(w, 0) + 1
    for w in tf:
        tf[w] /= total
    return tf

def compute_idf(all_docs):
    idf = {}
    N = len(all_docs)
    for doc in all_docs:
        for word in set(doc):        
            idf[word] = idf.get(word, 0) + 1
    for word in idf:
        idf[word] = math.log(N / idf[word]) if idf[word] > 0 else 0.0
    return idf

def compute_tfidf(tf, idf, vocab):
    return [tf.get(word, 0.0) * idf.get(word, 0.0) for word in vocab]

def distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def kmeans(vectors, k=2, iterations=100, tol=1e-4, seed=None):
    if seed is not None:
        random.seed(seed)
    n = len(vectors)
    if n == 0:
        return [], []
    if k > n:
        k = n

    initial_idxs = random.sample(range(n), k)
    centroids = [vectors[i][:] for i in initial_idxs]  

    for it in range(iterations):
        clusters = [[] for _ in range(k)]
        for i, vec in enumerate(vectors):
            dists = [distance(vec, c) for c in centroids]
            cid = dists.index(min(dists))
            clusters[cid].append(i)

        new_centroids = []
        for cluster in clusters:
            if len(cluster) == 0:
                new_centroids.append(random.choice(vectors)[:])
            else:
                m = len(vectors[0])
                centroid = []
                for j in range(m):
                    s = 0.0
                    for idx in cluster:
                        s += vectors[idx][j]
                    centroid.append(s / len(cluster))
                new_centroids.append(centroid)

        total_shift = sum(distance(c_old, c_new) for c_old, c_new in zip(centroids, new_centroids))

        centroids = new_centroids
        if total_shift < tol:
            break

    return clusters, centroids

SAFE_DOMAINS = ["yourcompany.com", "example.com"]

def has_suspicious_link(text):
    urls = re.findall(r'(https?://\S+|www\.\S+|[a-zA-Z0-9.-]+\.(com|net|org|vip|xyz|info|ru|vn)\b)', text)
    for url in urls:
        domain = url[0] if isinstance(url, tuple) else url
        domain = domain.replace("http://", "").replace("https://", "").split("/")[0].lower()
        if not any(sd in domain for sd in SAFE_DOMAINS):
            return True
    return False

spam_words = [
    "free" , "giảm","giá" , "tặng","ngay" , "giao","dịch",
    "vay" , "ưu","đãi" , "truy","cập" , "thông","tin",
    "trị","giá" , "kiếm","tiền" , "nhập" , "đầu","tư",
     "thu" , "vi","phạm" , "may","mắn" , "tài","khoản"
]

def email_spam_score(email, words):
    score = 0
    for sw in spam_words:
        if sw in words:
            score += 1
    if has_suspicious_link(email):
        score += 3
    return score

folder_path = "/content/drive/MyDrive/hocmay/email/email/"  
emails = load_emails_from_folder(folder_path)

if len(emails) == 0:
    print("Không tìm thấy email trong thư mục:", folder_path)
else:
    docs = [clean_text(e) for e in emails]
    tfs = [compute_tf(doc) for doc in docs]
    idf = compute_idf(docs)                 
    vocab = list(idf.keys())
    vectors = [compute_tfidf(tf, idf, vocab) for tf in tfs]

    clusters, centroids = kmeans(vectors, k=2, iterations=100, tol=1e-4, seed=42)

    print("\n\n=== phân cụm email ===")
    for cid, cluster in enumerate(clusters):
        print(f"\n--- CỤM {cid} (số email: {len(cluster)}) ---")
        for idx in sorted(cluster):
            score = email_spam_score(emails[idx], docs[idx])
            preview = emails[idx][:120].replace("\n"," ")
            print(f"#{idx:03d} | score={score:02d} | {preview}")

    print("\n\n=== phân loại email ===")
    for i in range(len(emails)):
        score = email_spam_score(emails[i], docs[i])
        predicted = "SPAM" if score >= 5 else "HAM"
        print(f"\nEmail #{i:03d}: score={score} → {predicted}\n{emails[i]}\n{'-'*80}")
