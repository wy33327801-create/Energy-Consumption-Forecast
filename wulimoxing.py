import numpy as np
import pandas as pd
import json
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os

# ---------------------- 配置项（可自定义） ----------------------
# 数据文件路径
DATA_PATH = r'D:/22031031datatestcle2.csv'
# 结果保存路径（自动创建）
SAVE_DIR = r'D:/power_prediction_results'
os.makedirs(SAVE_DIR, exist_ok=True)  # 确保保存目录存在

# 绘图配置
plt.rcParams["font.family"] = ["Arial", "SimHei"]  # 英文优先，兼容中文
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号
plt.rcParams["figure.dpi"] = 150  # 图片分辨率
plt.rcParams["figure.figsize"] = (12, 10)  # 默认图片尺寸

# ---------------------- 数据加载与预处理 ----------------------
# 读取CSV数据
df = pd.read_csv(
    DATA_PATH,
    low_memory=False,
    names=["can_speed", "acceleration", "motor_torque", "motor_speed", "motor_controller_bus_voltage",
           "motor_controller_bus_current", "motor_controller_temp", "total_current", "indoor_temp",
           "outdoor_temp", "soc(%)", "power", "label"]
)
print(f"Original dataset total samples: {len(df)}")

# 处理缺失值（用0填充）
df.fillna(value=0, inplace=True)
print(f"Missing values after filling:\n{df.isnull().sum()}")

# 转换数据类型为float64
df = df.astype(np.float64)
print(f"Data types:\n{df.dtypes}")

# 提取关键变量
X = df[["can_speed", "acceleration", "motor_torque", "motor_speed", "indoor_temp", "outdoor_temp"]].values
y = df["power"].values / 1000  # Convert to kW

# 计算转速变化率omega_dot (dω/dt)
omega_data = df["motor_speed"].values
omega_dot_data = np.gradient(omega_data)
X = np.column_stack((X, omega_dot_data))

# 划分训练集和测试集
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(X)),
    test_size=0.3, random_state=42, shuffle=True
)

# 提取训练/测试集变量
v_train = X_train[:, 0]  # Speed
a_train = X_train[:, 1]  # Acceleration
T_train = X_train[:, 2]  # Torque
omega_train = X_train[:, 3]  # Motor speed
T_in_train = X_train[:, 4]  # Indoor temperature
T_out_train = X_train[:, 5]  # Outdoor temperature
omega_dot_train = X_train[:, 6]  # Motor speed change rate

v_test = X_test[:, 0]
a_test = X_test[:, 1]
T_test = X_test[:, 2]
omega_test = X_test[:, 3]
T_in_test = X_test[:, 4]
T_out_test = X_test[:, 5]
omega_dot_test = X_test[:, 6]

print(f"Training set samples: {len(y_train)} ({len(y_train) / len(y):.1%})")
print(f"Test set samples: {len(y_test)} ({len(y_test) / len(y):.1%})")


# ---------------------- 模型定义 ----------------------
def f_drive_func(a, alpha1, alpha2, alpha3, omega_dot):
    """Drive state function"""
    return 1 + alpha1 * np.abs(a) + alpha2 * (a ** 2) + alpha3 * np.abs(omega_dot)


def P_aux_func(T_in, T_out, C_ac, P_ac0, P_base):
    """Auxiliary power function"""
    return (C_ac * np.abs(T_in - T_out) * P_ac0 + P_base)


def P_total_func(alpha1, alpha2, alpha3, C_ac, P_ac0, P_base, eta_rec,
                 a, omega_dot, T, i_g, eta_t, r, v, T_in, T_out):
    """Total power prediction function
    :return: P_total(t) in kW
    """
    f_drive_val = f_drive_func(a, alpha1, alpha2, alpha3, omega_dot)
    P_aux_val = P_aux_func(T_in, T_out, C_ac, P_ac0, P_base)

    # Calculate drive power term (convert to kW)
    drive_power_term = (T * i_g * eta_t / r) * v
    # Calculate energy recovery term
    rec_power_term = eta_rec * np.maximum(0, -drive_power_term)

    # Total power formula
    return f_drive_val * drive_power_term - rec_power_term + P_aux_val


# ---------------------- 模型拟合 ----------------------
# Mechanical parameters
i_g = 2.5  # Gear ratio
eta_t = 0.9  # Transmission efficiency
r = 0.635  # Wheel radius (m)


# Wrapper function for curve_fit
def train_wrapper(x, alpha1, alpha2, alpha3, C_ac, P_ac0, P_base, eta_rec):
    return P_total_func(
        alpha1, alpha2, alpha3, C_ac, P_ac0, P_base, eta_rec,
        a_train, omega_dot_train, T_train,
        i_g, eta_t, r,
        v_train, T_in_train, T_out_train
    )


# Initial parameter guess
p0 = [0.1, 0.05, 0.2, 0.5, 1.0, 2.0, 0.8]
# lower_bounds = [-100, -100, -200, 0, 1e-3, 1e-3, 0.1]  # P_ac0/P_base≥0.001，eta_rec≥0.1
# upper_bounds = [200, 100, 100, 10, 10, 20, 0.95]       # P_ac0≤10, P_base≤20（物理合理范围）
# Curve fitting
popt, pcov = curve_fit(
    train_wrapper,
    xdata=np.zeros_like(y_train),
    ydata=y_train,
    p0= p0,
    maxfev=50000,
    # bounds=(lower_bounds, upper_bounds),
    ftol=1e-10,  # 降低收敛阈值
    xtol=1e-10,
    method='trf'
 )

# ---------------------- 保存拟合参数 ----------------------
# Parameter names and values
param_names = ["alpha1", "alpha2", "alpha3", "C_ac", "P_ac0", "P_base", "eta_rec"]
param_values = popt
param_dict = dict(zip(param_names, param_values))

# # 验证P_ac0和P_base是否为正
# print("\n===== Parameter Bound Check =====")
# print(f"P_ac0 = {param_dict['P_ac0']:.6f} (≥0: {param_dict['P_ac0'] >= 0})")
# print(f"P_base = {param_dict['P_base']:.6f} (≥0: {param_dict['P_base'] >= 0})")

# Save to CSV
param_df = pd.DataFrame([param_dict])
param_df.to_csv(os.path.join(SAVE_DIR, 'fitted_parameters.csv'), index=False, encoding='utf-8-sig')

# Save to JSON (more readable)
with open(os.path.join(SAVE_DIR, 'fitted_parameters.json'), 'w', encoding='utf-8') as f:
    json.dump(param_dict, f, indent=4)

# Print parameters
print("\n===== Fitted Model Parameters =====")
for name, value in param_dict.items():
    print(f"{name}: {value:.6f}")

# ---------------------- 模型预测 ----------------------
# Training set prediction
P_train_pred = P_total_func(
    *popt,
    a_train, omega_dot_train, T_train,
    i_g, eta_t, r,
    v_train, T_in_train, T_out_train
)

# Test set prediction
P_test_pred = P_total_func(
    *popt,
    a_test, omega_dot_test, T_test,
    i_g, eta_t, r,
    v_test, T_in_test, T_out_test
)


# ---------------------- 误差分析与保存 ----------------------
def calculate_metrics(y_true, y_pred, dataset_name):
    """Calculate evaluation metrics and save results"""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    # Calculate MAPE (avoid division by zero)
    non_zero_mask = (y_true != 0) & (np.abs(y_true) > 1e-6)
    mape = np.mean(np.abs((y_pred - y_true)[non_zero_mask] / y_true[non_zero_mask]) * 100) if np.any(
        non_zero_mask) else 0

    # Metrics dictionary
    metrics = {
        "dataset": dataset_name,
        "RMSE (kW)": rmse,
        "MAE (kW)": mae,
        "MSE (kW²)": mse,
        "MAPE (%)": mape,
        "R²": r2
    }

    # Print metrics
    print(f"\n===== {dataset_name} Error Analysis =====")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f} kW")
    print(f"Mean Absolute Error (MAE): {mae:.4f} kW")
    print(f"Mean Squared Error (MSE): {mse:.4f} kW²")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"Coefficient of Determination (R²): {r2:.4f}")

    return y_pred - y_true, metrics


# Calculate metrics for training and test sets
train_errors, train_metrics = calculate_metrics(y_train, P_train_pred, "Training Set")
test_errors, test_metrics = calculate_metrics(y_test, P_test_pred, "Test Set")

# Save metrics to CSV
metrics_df = pd.DataFrame([train_metrics, test_metrics])
metrics_df.to_csv(os.path.join(SAVE_DIR, 'evaluation_metrics.csv'), index=False, encoding='utf-8-sig')


# ---------------------- 可视化（英文标题+保存图片） ----------------------
# 1. Power comparison plot (training + test)
def plot_power_comparison(y_true, y_pred, title, ax):
    plot_samples = min(500, len(y_true))
    ax.plot(range(plot_samples), y_true[:plot_samples], 'b', linestyle="solid", marker="o", label="Actual Power",
            alpha=0.7)
    ax.plot(range(plot_samples), y_pred[:plot_samples], 'r', linestyle="dotted", marker="x", label="Predicted Power",
            alpha=0.7)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Power (kW)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
plot_power_comparison(y_train, P_train_pred, "Training Set Power Comparison (First 500 Samples)", ax1)
plot_power_comparison(y_test, P_test_pred, "Test Set Power Comparison (First 500 Samples)", ax2)
plt.tight_layout()
# Save plot
fig.savefig(os.path.join(SAVE_DIR, 'power_comparison.png'), bbox_inches='tight', dpi=300)
plt.show(block=True)

# 2. Error distribution plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
# Training set error
ax1.hist(train_errors, bins=30, alpha=0.7, color='blue', edgecolor='black')
ax1.axvline(x=0, color='red', linestyle='--', label="Zero Error")
ax1.set_xlabel("Prediction Error (Predicted - Actual) (kW)")
ax1.set_ylabel("Frequency")
ax1.set_title("Training Set Error Distribution")
ax1.legend()
ax1.grid(alpha=0.3)

# Test set error
ax2.hist(test_errors, bins=30, alpha=0.7, color='orange', edgecolor='black')
ax2.axvline(x=0, color='red', linestyle='--', label="Zero Error")
ax2.set_xlabel("Prediction Error (Predicted - Actual) (kW)")
ax2.set_ylabel("Frequency")
ax2.set_title("Test Set Error Distribution")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(SAVE_DIR, 'error_distribution.png'), bbox_inches='tight', dpi=300)
plt.show(block=True)

# 3. Predicted vs Actual scatter plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
# Training set scatter
ax1.scatter(y_train, P_train_pred, alpha=0.5, color='blue')
max_train = max(y_train.max(), P_train_pred.max())
min_train = min(y_train.min(), P_train_pred.min())
ax1.plot([min_train, max_train], [min_train, max_train], 'r--')
ax1.set_xlabel("Actual Power (kW)")
ax1.set_ylabel("Predicted Power (kW)")
ax1.set_title("Training Set: Predicted vs Actual Power")
ax1.grid(alpha=0.3)

# Test set scatter
ax2.scatter(y_test, P_test_pred, alpha=0.5, color='orange')
max_test = max(y_test.max(), P_test_pred.max())
min_test = min(y_test.min(), P_test_pred.min())
ax2.plot([min_test, max_test], [min_test, max_test], 'r--')
ax2.set_xlabel("Actual Power (kW)")
ax2.set_ylabel("Predicted Power (kW)")
ax2.set_title("Test Set: Predicted vs Actual Power")
ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(SAVE_DIR, 'pred_vs_actual_scatter.png'), bbox_inches='tight', dpi=300)
plt.show(block=True)

# ---------------------- 最终提示 ----------------------
print(f"\nAll results saved to: {SAVE_DIR}")
print("Saved files:")
print("1. fitted_parameters.csv / fitted_parameters.json - Fitted model parameters")
print("2. evaluation_metrics.csv - Evaluation metrics (RMSE/MAE/R² etc.)")
print("3. power_comparison.png - Power comparison plot")
print("4. error_distribution.png - Error distribution plot")
print("5. pred_vs_actual_scatter.png - Predicted vs Actual scatter plot")