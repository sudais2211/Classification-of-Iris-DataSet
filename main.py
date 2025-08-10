import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("Iris.csv")
print("Welcome to the Iris Flower Species Chatbot!\n")

# Show scatter matrix plot once at start
sns.pairplot(df.iloc[:, 1:6], hue="Species")
plt.suptitle("Feature Scatter Matrix", y=1.02)
plt.show()

# Prepare data
X = df.iloc[:, 1:5]
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
log_model = LogisticRegression(max_iter=200)
log_model.fit(X_train, y_train)

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train, y_train)

# Show accuracies & confusion matrix once at start
print("\nModel performance on test data:")
for model_name, model, y_pred in [("Logistic Regression", log_model, log_model.predict(X_test)),
                                 ("K-Nearest Neighbors", knn_model, knn_model.predict(X_test))]:
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{model_name} Accuracy: {acc:.2f}")
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title(f"{model_name} Confusion Matrix")
    plt.show()
    print(classification_report(y_test, y_pred))

# Chatbot loop
while True:
    print("\nEnter flower measurements to predict species (or type 'exit' to quit):")
    try:
        sl = input("Sepal Length (cm): ").strip()
        if sl.lower() == 'exit':
            print("Goodbye! Thanks for chatting with the Iris Flower Bot 🌸")
            break
        sw = input("Sepal Width (cm): ").strip()
        if sw.lower() == 'exit':
            print("Goodbye! Thanks for chatting with the Iris Flower Bot 🌸")
            break
        pl = input("Petal Length (cm): ").strip()
        if pl.lower() == 'exit':
            print("Goodbye! Thanks for chatting with the Iris Flower Bot 🌸")
            break
        pw = input("Petal Width (cm): ").strip()
        if pw.lower() == 'exit':
            print("Goodbye! Thanks for chatting with the Iris Flower Bot 🌸")
            break
        
        # Convert to float, validate input
        measurements = [float(sl), float(sw), float(pl), float(pw)]
        
    except ValueError:
        print("Oops! Please enter valid numbers for all measurements.")
        continue

    # Prepare DataFrame for prediction
    user_df = pd.DataFrame([measurements], columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])

      # Predict species using KNN
    prediction = knn_model.predict(user_df)[0]
    probs = knn_model.predict_proba(user_df)[0]
    
    # Get confidence (max probability)
    confidence = max(probs) * 100

    print(f"🌼 The Iris Flower Bot predicts: {prediction} with {confidence:.2f}% confidence.")
