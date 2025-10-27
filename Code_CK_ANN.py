import numpy as np

# Dữ liệu gốc
x_raw = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32)
y_raw = np.array([1, 4, 9, 16, 25, 36, 49, 64, 81, 100], dtype=np.float32)

# Hàm chuẩn hoá Min-Max
def min_max_scale(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

# Chuẩn hoá dữ liệu
x = min_max_scale(x_raw)
y = min_max_scale(y_raw)

# Hàm kích hoạt và đạo hàm
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Khởi tạo trọng số và bias
init_weight = 1 / 7  # ≈ 0.142857
w1 = np.full((1, 2), init_weight)  # Trọng số input → hidden (1 input × 2 neurons)
b1 = np.full((2,), init_weight)    # Bias hidden layer (2 neurons)
w2 = np.full((2, 1), init_weight)  # Trọng số hidden → output (2 neurons × 1 output)
b2 = np.full((1,), init_weight)    # Bias output layer (1 neuron)

# Hàm làm tròn
def round_arr(arr):
    return np.round(arr, 6)

# Tham số huấn luyện
learning_rate = 0.6
max_epochs = 10000
loss_threshold = 0.001

# Huấn luyện mạng
for epoch in range(max_epochs):
    # Forward pass
    z1 = np.dot(x.reshape(-1, 1), w1) + b1  # Tính z1 = x * w1 + b1
    a1 = sigmoid(z1)                        # Tính a1 = sigmoid(z1)
    z2 = np.dot(a1, w2) + b2               # Tính z2 = a1 * w2 + b2
    y_pred = z2.flatten()                   # Dự đoán đầu ra

    # Tính loss (MSE)
    loss = np.mean((y_pred - y) ** 2)

    # In tiến trình
    if epoch % 500 == 0 or loss < loss_threshold:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

    # Kiểm tra điều kiện dừng sớm
    if loss < loss_threshold:
        break

    # Backward pass
    # Output layer
    dL_dy_pred = 2 * (y_pred - y) / len(y)    # Đạo hàm loss theo y_pred
    dL_dz2 = dL_dy_pred.reshape(-1, 1)        # Đạo hàm loss theo z2

    dL_dw2 = np.dot(a1.T, dL_dz2)             # Đạo hàm loss theo w2
    dL_db2 = np.sum(dL_dz2, axis=0)           # Đạo hàm loss theo b2

    # Hidden layer
    dz2_da1 = w2.T                            # Đạo hàm z2 theo a1
    dL_da1 = np.dot(dL_dz2, dz2_da1)          # Đạo hàm loss theo a1
    da1_dz1 = sigmoid_derivative(a1)          # Đạo hàm a1 theo z1
    dL_dz1 = dL_da1 * da1_dz1                 # Đạo hàm loss theo z1
    dL_dw1 = np.dot(x.reshape(-1, 1).T, dL_dz1)  # Đạo hàm loss theo w1
    dL_db1 = np.sum(dL_dz1, axis=0)           # Đạo hàm loss theo b1

    # Cập nhật trọng số
    w2 -= learning_rate * dL_dw2
    b2 -= learning_rate * dL_db2
    w1 -= learning_rate * dL_dw1
    b1 -= learning_rate * dL_db1

# In kết quả
print("\n== Trọng số khởi tạo ==")
print("w1:", round_arr(np.full((1, 2), init_weight)))
print("b1:", round_arr(np.full((2,), init_weight)))
print("w2:", round_arr(np.full((2, 1), init_weight)))
print("b2:", round_arr(np.full((1,), init_weight)))

print("\n== Kết quả 5 epoch đầu ==")
for i in range(5):
    print(f"\nEpoch {i}:")
    print("Loss:", round(history['loss'][i], 6))
    print("Output:", round_arr(history['y_pred'][i]))
    print("w1:", round_arr(history['w1'][i]))
    print("w2:", round_arr(history['w2'][i]))

print("\n== Kết quả sau cùng ==")
print(f"Mạng hội tụ ở epoch: {epoch}")
print("Loss cuối:", round(loss, 6))
print("Output cuối:", round_arr(y_pred))
print("w1 cuối:", round_arr(w1))
print("b1 cuối:", round_arr(b1))
print("w2 cuối:", round_arr(w2))
print("b2 cuối:", round_arr(b2))

# Dự đoán cho đầu vào mới x = 17
x_input = np.array([17.0], dtype=np.float32)

# Chuẩn hoá đầu vào
x_min = np.min(x_raw)
x_max = np.max(x_raw)
x_input_scaled = (x_input - x_min) / (x_max - x_min)

# Forward pass thủ công
z1_manual = np.dot(x_input_scaled, w1) + b1  # Tính z1
a1_manual = sigmoid(z1_manual)               # Tính a1
z2_manual = np.dot(a1_manual, w2) + b2      # Tính z2
y_pred_manual = z2_manual.flatten()[0]      # Dự đoán đầu ra (scaled)

# Giải chuẩn hoá đầu ra về giá trị thật
y_min = np.min(y_raw)
y_max = np.max(y_raw)
y_pred_original = y_pred_manual * (y_max - y_min) + y_min

# Ground truth: y = x^2 = 17^2 = 289
y_true = 289.0
error = y_pred_original - y_true

# In kết quả dự đoán
print("\n== Dự đoán đầu vào x = 17 ==")
print(f"x_input_scaled: {x_input_scaled[0]:.6f}")
print(f"z1: {round_arr(z1_manual)}")
print(f"a1: {round_arr(a1_manual)}")
print(f"z2 (scaled): {y_pred_manual:.6f}")
print(f"y_pred_original: {y_pred_original:.6f}")
print(f"y_true (ground truth): {y_true}")
print(f"Error: {error:.6f}")