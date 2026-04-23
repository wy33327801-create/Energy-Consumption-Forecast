import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import shap
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from PIL import Image
import seaborn as sns

# ===================== 全局字体与格式设置（关键修改） =====================
plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
# 强制使用 Unicode 减号（解决连字符问题）
plt.rcParams['axes.unicode_minus'] = False
# 千位分隔符格式化器
comma_formatter = mticker.StrMethodFormatter("{x:,.0f}")

shap.initjs()


def load_and_preprocess_new_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    columns = [
        "CAN Speed", "Acceleration", "Motor Torque", "Motor Speed",
        "Controller Voltage", "Controller Current", "Controller Temp",
        "Total Current", "Interior Temp", "Exterior Temp", "Power", "SOC (%)", "Label"
    ]
    df = pd.read_csv(data_path, low_memory=False, names=columns)

    if 'Power' not in df.columns:
        raise ValueError("Data must contain 'Power' column as target variable")

    features = ["CAN Speed", "Acceleration", "Motor Torque", "Motor Speed", "Interior Temp", "Exterior Temp"]
    X = df[features].copy()
    y = df['Power'].copy()

    return X, y, df


def plot_single_dependence(feat, X_test, shap_values, save_path, label):
    """绘制单个特征依赖图 + 子图编号"""
    plt.figure(figsize=(8, 6), dpi=300)
    grid = plt.GridSpec(4, 4, hspace=0.3, wspace=0.3)

    # 主图
    main_ax = plt.subplot(grid[1:, :-1])
    x = X_test[feat].values
    y = shap_values[:, X_test.columns.get_loc(feat)]

    main_ax.scatter(x, y, s=10, alpha=0.7, color="#6A9ACE")
    sns.regplot(x=x, y=y, scatter=False, lowess=True, color="#FF6B6B", ax=main_ax)
    main_ax.axhline(y=0, color='black', linestyle='-.', linewidth=1)
    main_ax.set_xlabel(feat, fontsize=12)
    main_ax.set_ylabel("SHAP value", fontsize=12)
    main_ax.spines['top'].set_visible(False)
    main_ax.spines['right'].set_visible(False)
    # 关键修改：添加千位分隔符
    main_ax.xaxis.set_major_formatter(comma_formatter)
    main_ax.yaxis.set_major_formatter(comma_formatter)

    # 子图编号 (a)(b)(c)...
    main_ax.text(0.02, 0.98, label, transform=main_ax.transAxes,
                 fontsize=14, fontweight='bold', va='top', ha='left')

    # 顶部密度
    top_ax = plt.subplot(grid[0, :-1], sharex=main_ax)
    sns.kdeplot(x=x, fill=True, color="#6A9ACE", ax=top_ax)
    top_ax.axis('off')

    # 右侧密度
    right_ax = plt.subplot(grid[1:, -1], sharey=main_ax)
    sns.kdeplot(y=y, fill=True, color="#6A9ACE", ax=right_ax)
    right_ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    return Image.open(save_path)


def plot_interaction_dependence(f1, f2, X_test, shap_values, save_path, label):
    """绘制交互依赖图 + 子图编号"""
    plt.figure(figsize=(8, 6), dpi=300)
    grid = plt.GridSpec(4, 4, hspace=0.3, wspace=0.3)

    # 主图
    main_ax = plt.subplot(grid[1:, :-1])
    x = X_test[f1].values
    y = shap_values[:, X_test.columns.get_loc(f1)]
    c = X_test[f2].values

    sc = main_ax.scatter(x, y, c=c, cmap="viridis", s=10, alpha=0.7)
    sns.regplot(x=x, y=y, scatter=False, lowess=True, color="red", ax=main_ax)
    main_ax.axhline(y=0, color='black', linestyle='-.', linewidth=1)
    main_ax.set_xlabel(f1, fontsize=12)
    main_ax.set_ylabel("SHAP value", fontsize=12)
    main_ax.spines['top'].set_visible(False)
    main_ax.spines['right'].set_visible(False)
    plt.colorbar(sc, ax=main_ax, label=f2, shrink=0.8)
    # 关键修改：添加千位分隔符
    main_ax.xaxis.set_major_formatter(comma_formatter)
    main_ax.yaxis.set_major_formatter(comma_formatter)

    # 子图编号 (a)(b)(c)...
    main_ax.text(0.02, 0.98, label, transform=main_ax.transAxes,
                 fontsize=14, fontweight='bold', va='top', ha='left')

    # 顶部密度
    top_ax = plt.subplot(grid[0, :-1], sharex=main_ax)
    sns.kdeplot(x=x, fill=True, color="#6A9ACE", ax=top_ax)
    top_ax.axis('off')

    # 右侧密度
    right_ax = plt.subplot(grid[1:, -1], sharey=main_ax)
    sns.kdeplot(y=y, fill=True, color="#6A9ACE", ax=right_ax)
    right_ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    return Image.open(save_path)


def shap_analysis(model, X_test, result_dir):
    scaler = StandardScaler()
    X_test_std = pd.DataFrame(scaler.fit_transform(X_test), columns=X_test.columns, index=X_test.index)

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    base_value = explainer.expected_value
    if isinstance(base_value, list):
        base_value = base_value[0]

    # ===================== 1. 组合图：蜂巢+力量图 =====================
    DPI = 300
    WIDTH = 14
    HEIGHT_COMBO = 8
    HEIGHT_FORCE = 4

    plt.figure(figsize=(WIDTH, HEIGHT_COMBO), dpi=DPI)
    shap.summary_plot(shap_values, X_test_std, feature_names=X_test_std.columns, plot_type="dot", show=False)
    ax1 = plt.gca()
    ax2 = ax1.twiny()

    feature_importance = np.abs(shap_values).mean(axis=0)
    features = X_test_std.columns
    sorted_idx = np.argsort(feature_importance)

    ax2.barh(np.arange(len(features)), feature_importance[sorted_idx], alpha=0.2, color='steelblue')
    ax2.set_xlim(0, max(feature_importance) * 1.1)
    ax2.set_ylim(ax1.get_ylim())
    ax2.axhline(y=5, color='gray', linewidth=1)

    ax1.set_xlabel('Shapley Value Contribution (Bee Swarm)', fontsize=12)
    ax2.set_xlabel('Mean Shapley Value (Feature Importance)', fontsize=12)
    ax2.xaxis.set_label_position('top')
    ax2.xaxis.tick_top()

    # 关键修改：为双坐标轴添加千位分隔符
    ax1.xaxis.set_major_formatter(comma_formatter)
    ax2.xaxis.set_major_formatter(comma_formatter)

    plt.tight_layout()
    combo_path = os.path.join(result_dir, "temp_combo.png")
    plt.savefig(combo_path, dpi=DPI, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(WIDTH, HEIGHT_FORCE), dpi=DPI)
    shap.force_plot(base_value, shap_values[0], X_test.iloc[0].values, feature_names=X_test.columns.tolist(),
                    matplotlib=True, show=False)
    plt.title("SHAP Force Plot (Sample Prediction)", fontsize=14, pad=15)
    # 关键修改：为力导向图的坐标轴添加千位分隔符
    force_ax = plt.gca()
    force_ax.xaxis.set_major_formatter(comma_formatter)
    plt.tight_layout()
    force_path = os.path.join(result_dir, "temp_force.png")
    plt.savefig(force_path, dpi=DPI, bbox_inches='tight')
    plt.close()

    im1 = Image.open(combo_path)
    im2 = Image.open(force_path)
    new_width = im1.width
    im2 = im2.resize((new_width, im2.height), Image.Resampling.LANCZOS)
    total_height = im1.height + im2.height
    combined = Image.new('RGB', (new_width, total_height), 'white')
    combined.paste(im1, (0, 0))
    combined.paste(im2, (0, im1.height))
    final_path = os.path.join(result_dir, "SHAP_FINAL_COMBINED.png")
    combined.save(final_path, dpi=(DPI, DPI))
    os.remove(combo_path)
    os.remove(force_path)
    print("✅ 组合图生成完成")

    # ===================== 2. 生成8张带编号的子图 =====================
    temp_dir = os.path.join(result_dir, "temp_plots")
    os.makedirs(temp_dir, exist_ok=True)
    image_list = []
    labels = [f'({chr(ord("a") + i)})' for i in range(8)]  # (a) to (h)

    # 6张单特征依赖图
    for i, feat in enumerate(X_test.columns):
        temp_path = os.path.join(temp_dir, f"temp_{feat}.png")
        img = plot_single_dependence(feat, X_test, shap_values, temp_path, labels[i])
        image_list.append(img)

    # 2张交互依赖图
    inter_pairs = [("Motor Torque", "Motor Speed"), ("CAN Speed", "Acceleration")]
    for i, (f1, f2) in enumerate(inter_pairs):
        temp_path = os.path.join(temp_dir, f"temp_{f1}_{f2}.png")
        img = plot_interaction_dependence(f1, f2, X_test, shap_values, temp_path, labels[6 + i])
        image_list.append(img)

    # ===================== 3. 拼接成 4行×2列 组图 =====================
    n_rows = 4
    n_cols = 2
    img_w, img_h = image_list[0].size

    total_w = img_w * n_cols
    total_h = img_h * n_rows
    combined_big = Image.new('RGB', (total_w, total_h), 'white')

    for idx, img in enumerate(image_list):
        row = idx // n_cols
        col = idx % n_cols
        x = col * img_w
        y = row * img_h
        combined_big.paste(img, (x, y))

    # 保存 PNG + PDF（论文格式）
    big_png = os.path.join(result_dir, "SHAP_8_SUBPLOTS_4x2.png")
    big_pdf = os.path.join(result_dir, "SHAP_8_SUBPLOTS_4x2.pdf")

    combined_big.save(big_png, dpi=(300, 300))
    combined_big.save(big_pdf, "PDF", resolution=300)  # 高清PDF

    print("✅ 4行2列组图生成完成（带编号+PDF）")

    # 清理临时文件
    for file in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, file))
    os.rmdir(temp_dir)

    # ===================== 4. 保留原有图表 =====================
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_std, plot_type="bar", show=False)
    plt.title("Feature Importance", pad=20)
    # 关键修改：为条形图添加千位分隔符
    bar_ax = plt.gca()
    bar_ax.xaxis.set_major_formatter(comma_formatter)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "feature_importance_bar.png"), dpi=600, bbox_inches="tight")
    plt.close()

    try:
        force_plot = shap.force_plot(base_value, shap_values[0], X_test.iloc[0].values, feature_names=X_test.columns)
        shap.save_html(os.path.join(result_dir, "shap_force_plot.html"), force_plot)
    except:
        pass

    return shap_values


def main():
    model_dir = 'power_prediction_models_T'
    new_data_path = r'D:/22031031datatest.csv'
    result_dir = 'evaluation_results（shap）'

    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    X, y, _ = load_and_preprocess_new_data(new_data_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = joblib.load(os.path.join(model_dir, 'XGBoost.pkl'))
    shap_values = shap_analysis(model, X_test, result_dir)

    print("\n🎉 所有图表生成完毕！")


if __name__ == "__main__":
    main()