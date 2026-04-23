import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import shap
import joblib
import os
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from sklearn.feature_selection import f_regression
import warnings

warnings.filterwarnings('ignore')

# ===================== 全局学术期刊样式统一 =====================
plt.style.use('default')
plt.rcParams["font.family"] = ["Times New Roman", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False  # 正确减号 −
plt.rcParams['legend.fontsize'] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
DPI = 600

# 千位逗号格式化 10000 → 10,000
comma_fmt = mticker.StrMethodFormatter("{x:,.0f}")

# 国际论文标准配色
COLOR_TRUE = '#000000'
COLOR_PRED = '#2E86AB'
COLOR_FIT = '#E63946'
COLOR_ERROR_PALETTE = [
    '#2E86AB', '#F4A261', '#E76F51', '#A8DADC', '#457B9D'
]

# 特征名映射
FEATURE_MAPPING = {
    'can速度': 'CAN_Speed',
    '加速度': 'Acceleration',
    '电机扭矩': 'Motor_Torque',
    '电机转速': 'Motor_Speed',
    '电机控制器母线电压': 'Motor_Controller_Bus_Voltage',
    '电机控制器母线电流': 'Motor_Controller_Bus_Current',
    '电机控制器温度': 'Motor_Controller_Temperature',
    '总电流': 'Total_Current',
    '车内温度': 'Interior_Temperature',
    '车外温度': 'Exterior_Temperature',
    '功率': 'Power',
    'soc值(%)1': 'SOC_Value(%)',
    '标签': 'Label'
}


# ---------------------- 1. 加载模型 ----------------------
def load_models_and_config(model_dir):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    features = joblib.load(os.path.join(model_dir, 'features.pkl'))
    use_scaled = joblib.load(os.path.join(model_dir, 'use_scaled.pkl'))
    train_medians = joblib.load(os.path.join(model_dir, 'train_medians.pkl'))

    models = {}
    try:
        lgb_wrapper = joblib.load(os.path.join(model_dir, 'LightGBM.pkl'))
        models['LightGBM'] = lgb_wrapper.booster_
    except:
        models['LightGBM'] = joblib.load(os.path.join(model_dir, 'LightGBM.pkl'))
    try:
        xgb_wrapper = joblib.load(os.path.join(model_dir, 'XGBoost.pkl'))
        models['XGBoost'] = xgb_wrapper.get_booster()
    except:
        models['XGBoost'] = joblib.load(os.path.join(model_dir, 'XGBoost.pkl'))

    models['CatBoost'] = joblib.load(os.path.join(model_dir, 'CatBoost.pkl'))
    models['AdaBoost'] = joblib.load(os.path.join(model_dir, 'AdaBoost.pkl'))
    models['GBDT'] = joblib.load(os.path.join(model_dir, 'GBDT.pkl'))

    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl')) if use_scaled else None
    print(f"已加载模型: {list(models.keys())}")
    return models, features, scaler, train_medians, use_scaled


# ---------------------- 2. 数据预处理 ----------------------
def load_and_preprocess_new_data(data_path, features):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    df = pd.read_csv(data_path, low_memory=False, names=list(FEATURE_MAPPING.keys()))
    if '功率' not in df.columns:
        raise ValueError("必须包含'功率'列")

    X = df[features].copy()
    y = df['功率'].copy()
    df_original = df.copy()
    return X, y, df_original


# ---------------------- 3. 预测 ----------------------
def predict_with_models(models, X, scaler, use_scaled, original_features):
    predictions = {}
    X_processed = X.copy()
    if use_scaled and scaler is not None:
        X_processed = scaler.transform(X_processed)
        X_processed = pd.DataFrame(X_processed, columns=original_features)

    for name, model in models.items():
        if name == 'XGBoost':
            predictions[name] = model.predict(xgb.DMatrix(X_processed))
        else:
            predictions[name] = model.predict(X_processed)
    return predictions, X_processed


# ---------------------- 4. 评估 ----------------------
def evaluate_predictions(y_true, predictions):
    def metrics(y_t, y_p):
        rmse = np.sqrt(mean_squared_error(y_t, y_p))
        mae = mean_absolute_error(y_t, y_p)
        r2 = r2_score(y_t, y_p)
        nz = y_t != 0
        mape = np.mean(np.abs((y_t[nz] - y_p[nz]) / y_t[nz])) * 100 if nz.any() else 0
        return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'R²': r2}

    res = {n: metrics(y_true, p) for n, p in predictions.items()}
    print("\n==================== 模型评估结果 ====================")
    print(f"{'Model':<12} {'RMSE':<10} {'MAE':<10} {'MAPE':<10} {'R²':<10}")
    for m in sorted(res.keys(), key=lambda x: res[x]['R²'], reverse=True):
        d = res[m]
        print(f"{m:<12} {d['RMSE']:<10.4f} {d['MAE']:<10.4f} {d['MAPE']:<10.2f} {d['R²']:<10.4f}")
    return res


# ---------------------- 统一设置坐标轴千位分隔符 ----------------------
def set_axis_format(ax):
    ax.xaxis.set_major_formatter(comma_fmt)
    ax.yaxis.set_major_formatter(comma_fmt)


# ---------------------- 🔥 完美格式：5.2×10⁻⁵ ----------------------
def format_sci_clean(x):
    if x == 1.0:
        return "1"
    if x < 1e-30:
        return "0"

    a = f"{x:.1e}"
    mantissa, exp = a.split("e")
    exp = exp.replace("+", "").lstrip("0")

    # 期刊标准：5.2×10⁻⁵
    return f"{mantissa}×10{exp}"


# ---------------------- 3行×2列 6张图 ----------------------
def generate_combined_6_plots(y_true, predictions, df_original, features, result_dir):
    save_dir = os.path.join(result_dir, 'combined_6_plots_3x2')
    os.makedirs(save_dir, exist_ok=True)
    y_true = y_true.values

    speed_col = 'can速度'
    acc_col = '加速度'
    temp_cols = ['车内温度', '车外温度']
    X_raw = df_original[features].copy()

    for model_name, y_pred in predictions.items():
        res = y_pred - y_true
        sigma = np.std(res)
        lower = y_pred - 1.96 * sigma
        upper = y_pred + 1.96 * sigma

        fig, axes = plt.subplots(3, 2, figsize=(20, 24))
        fig.suptitle(f'{model_name} — Diagnostic Analysis', fontsize=20, y=0.98)
        axes = axes.flatten()

        # (a) Residual vs Speed
        ax0 = axes[0]
        ax0.scatter(X_raw[speed_col], res, s=6, alpha=0.4, color=COLOR_PRED)
        ax0.axhline(0, color=COLOR_FIT, ls='--', lw=2)
        ax0.set_title('(a) Residual vs Speed', fontsize=14)
        ax0.set_xlabel('Speed')
        ax0.set_ylabel('Residual')
        set_axis_format(ax0)

        # (b) Residual vs Acceleration
        ax1 = axes[1]
        ax1.scatter(X_raw[acc_col], res, s=6, alpha=0.4, color=COLOR_PRED)
        ax1.axhline(0, color=COLOR_FIT, ls='--', lw=2)
        ax1.set_title('(b) Residual vs Acceleration', fontsize=14)
        ax1.set_xlabel('Acceleration')
        ax1.set_ylabel('Residual')
        set_axis_format(ax1)

        # (c) Residual vs Temperature
        ax2 = axes[2]
        for tc in temp_cols:
            ax2.scatter(X_raw[tc], res, s=6, alpha=0.4, label=FEATURE_MAPPING.get(tc, tc))
        ax2.axhline(0, color=COLOR_FIT, ls='--', lw=2)
        ax2.set_title('(c) Residual vs Temperature', fontsize=14)
        ax2.set_xlabel('Temperature')
        ax2.set_ylabel('Residual')
        ax2.legend()
        set_axis_format(ax2)

        # (d) Residual Distribution
        ax3 = axes[3]
        max_err = np.clip(np.percentile(np.abs(res), 99), 1, None)
        bins = np.linspace(-max_err, max_err, 50)
        ax3.hist(res, bins=bins, alpha=0.6, color=COLOR_PRED, density=True, edgecolor='black', linewidth=0.5)
        ax3.axvline(0, color='black', linestyle='--', linewidth=1.5)
        ax3.set_title('(d) Residual Distribution', fontsize=14)
        ax3.set_xlabel('Residual')
        ax3.set_ylabel('Density')
        set_axis_format(ax3)

        # (e) Prediction Interval
        ax4 = axes[4]
        s_idx = np.sort(np.random.choice(len(y_true), min(300, len(y_true)), replace=False))
        ax4.plot(s_idx, y_true[s_idx], 'k-', lw=2.5, label='Actual')
        ax4.plot(s_idx, y_pred[s_idx], color=COLOR_PRED, lw=2, label='Predicted')
        ax4.fill_between(s_idx, lower[s_idx], upper[s_idx], alpha=0.3, color='#A8DADC', label='95% PI')
        ax4.set_title('(e) 95% Prediction Interval', fontsize=14)
        ax4.set_xlabel('Sample Index')
        ax4.set_ylabel('Power')
        ax4.legend()
        set_axis_format(ax4)

        # (f) Model Significance (paired t-test)
        ax5 = axes[5]
        model_names = list(predictions.keys())
        n_models = len(model_names)
        p_matrix = np.ones((n_models, n_models))

        for i in range(n_models):
            for j in range(i + 1, n_models):
                err_i = predictions[model_names[i]] - y_true
                err_j = predictions[model_names[j]] - y_true
                _, p_val = stats.ttest_rel(err_i, err_j)
                p_matrix[i, j] = p_val
                p_matrix[j, i] = p_val

        np.fill_diagonal(p_matrix, 1.0)
        p_df = pd.DataFrame(p_matrix, index=model_names, columns=model_names)

        # 🔥 最终正确格式
        annot = p_df.applymap(format_sci_clean)

        sns.heatmap(p_df, annot=annot, fmt='s', cmap='coolwarm',
                    cbar_kws={'label': 'p-value'}, ax=ax5, annot_kws={"size": 10})
        ax5.set_title('(f) Model Significance (paired t-test)', fontsize=14)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(save_dir, f'{model_name}_3x2_6plots.eps'), format='eps', dpi=DPI, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, f'{model_name}_3x2_6plots.png'), format='png', dpi=DPI, bbox_inches='tight')
        plt.close()
        print(f"✅ {model_name} 组合图已生成")


# ---------------------- 主函数 ----------------------
def main():
    model_dir = 'power_prediction_models_T'
    new_data_path = r'D:\22031031datatest.csv'
    result_dir = 'paper_figures_final0331'

    models, features, scaler, train_medians, use_scaled = load_models_and_config(model_dir)
    X, y, df_original = load_and_preprocess_new_data(new_data_path, features)
    X = X.fillna(train_medians)
    predictions, X_processed = predict_with_models(models, X, scaler, use_scaled, features)
    metrics = evaluate_predictions(y, predictions)

    generate_combined_6_plots(y, predictions, df_original, features, result_dir)
    print("\n🎉 全部运行完成！3行×2列 6张图已生成！")


if __name__ == "__main__":
    main()