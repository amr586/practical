import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# 1. قراءة البيانات
X, y = load_digits(n_class=2, return_X_y=True)

# 2. تقسيم البيانات وتطبيع القيم (Normalization) من 0 لـ 1
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.25, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# 3. إنشاء وتدريب الشبكة العصبية (ANN)
net = MLPClassifier(
    hidden_layer_sizes=(8,),
    activation="tanh",
    batch_size=10,
    learning_rate_init=0.01,
    random_state=42,
)

epochs = 10
acc = []
losses = []

for i in range(epochs):
  net.partial_fit(X_train, y_train, classes=[0, 1])
  losses.append(net.loss_)
  acc.append(100 * net.score(X_train, y_train))
  print(f"Epoch {i+1:2d} | Loss: {net.loss_:.4f} | Train Acc: {acc[i]:.1f}%")

pred = net.predict(X_test)
print(f"Test accuracy: {net.score(X_test, y_test):.1%}")

# 4. عرض أول 6 صور اختبار مع التوقع
fig, axes = plt.subplots(1, 6, figsize=(10, 2))
for i, ax in enumerate(axes):
  ax.imshow(X_test[i].reshape(8, 8), cmap="gray")
  ax.set_title(f"True: {y_test[i]}\nPred: {pred[i]}")
  ax.axis("off")
plt.tight_layout()
plt.show()

# 5. رسم منحنى الفقد، الدقة، ومصفوفة الارتباك (Confusion Matrix)
steps = range(1, epochs + 1)
fig, ax = plt.subplots(1, 3, figsize=(12, 3))

ax[0].plot(steps, losses, "o-", color="tomato")
ax[0].set(title="Training loss", xlabel="Epoch")

ax[1].plot(steps, acc, "o-", color="teal")
ax[1].set(title="Train accuracy (%)", xlabel="Epoch")

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, ax=ax[2], cmap="Blues", colorbar=False
)
ax[2].set_title("Test confusion matrix")

plt.tight_layout()
plt.show()