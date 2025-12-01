import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from google.colab import drive
import seaborn as sns
import matplotlib.pyplot as plt

drive.mount('/content/drive')

spam_folder = "/content/drive/MyDrive/hocmay/email/spam"
ham_folder  = "/content/drive/MyDrive/hocmay/email/ham"

def load_txt_folder(folder_path, label):
    texts = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            full_path = os.path.join(folder_path, filename)
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                texts.append([content, label])
    return texts

spam_data = load_txt_folder(spam_folder, "spam")
ham_data  = load_txt_folder(ham_folder, "ham")

df = pd.DataFrame(spam_data + ham_data, columns=["text", "label"])

print("Số email spam:", len(spam_data))
print("Số email ham :", len(ham_data))

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

svm = LinearSVC()
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)

print("\n===== KẾT QUẢ KIỂM THỬ =====")
print(classification_report(y_test, y_pred))

acc = accuracy_score(y_test, y_pred)
print(f"Độ chính xác (Accuracy): {acc*100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"])
plt.title("Confusion Matrix – SVM Email Classification")
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.show()

print("\n===== 5 email trong tập test + dự đoán =====")
num_show = min(5, len(y_test))

for i in range(num_show):
    idx = y_test.index[i]    
    print(f"\n--- Email {i+1} ---")
    print("Nhãn thực tế:", y_test.iloc[i])
    print("Dự đoán:", y_pred[i])
    print("Nội dung:")
    print(df['text'].iloc[idx][:500], "...")  

def predict_email(text):
    vec = vectorizer.transform([text])
    return svm.predict(vec)[0]
