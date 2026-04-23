import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, RandomizedSearchCV
import matplotlib.pyplot as plt
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ===================== 全局样式 =====================
plt.rcParams["font.family"] = ["Times New Roman", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
DPI = 600

COLOR_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
MODEL_NAMES = ['LightGBM', 'XGBoost', 'GBDT', 'CatBoost', 'AdaBoost']

# ===================== 1. 数据加载 =====================
def load_and_prepare_data(train_path):
    print("加载训练集数据...")
    df_train = pd.read_csv(
        train_path,
        low_memory=False,
        names=["can速度", "加速度", "电机扭矩", "电机转速", "电机控制器母线电压",
               "电机控制器母线电流", "电机控制器温度", "总电流", "车内温度",
               "车外温度", "功率", "soc值(%)1", "标签"]
    )
    features = ['can速度', '加速度', '电机扭矩', '电机转速', '车内温度', '车外温度']
    target = '功率'
    df_train.fillna(0, inplace=True)
    df_train = df_train.astype(np.float64)
    X = df_train[features].copy()
    y = df_train[target].copy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_train = pd.DataFrame(X_train, columns=features)
    X_val = pd.DataFrame(X_val, columns=features)
    return X_train, y_train, X_val, y_val, features, scaler, train_medians

# ===================== 2. 训练单个模型 + 记录所有 RMSE =====================
def train_and_track_rmse(model, param_dist, X_train, y_train, X_val, y_val, n_iter=20):
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=3,
        scoring='neg_root_mean_squared_error',
        random_state=42,
        n_jobs=-1
    )
    search.fit(X_train, y_train)

    val_rmses = []
    for params in search.cv_results_['params']:
        m = model.__class__(**params)
        if hasattr(m, 'verbose'):
            m.verbose = 0
        m.fit(X_train, y_train)
        rmse = np.sqrt(mean_squared_error(y_val, m.predict(X_val)))
        val_rmses.append(rmse)

    return search.best_estimator_, search.best_params_, val_rmses, min(val_rmses)

# ===================== 3. 所有模型训练 + 追踪 RMSE =====================
def train_all_models(X_train, y_train, X_val, y_val):
    from scipy.stats import randint, uniform
    n_iter = 20

    models = {}
    best_params = {}
    rmse_histories = {}
    best_rmses = {}

    # ---------------- LightGBM ----------------
    lgb_model = lgb.LGBMRegressor(random_state=42, verbose=-1)
    lgb_dist = {
        'n_estimators': randint(100, 1000),
        'learning_rate': uniform(0.01, 0.19),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4),
        'reg_alpha': uniform(0, 10),
        'reg_lambda': uniform(0, 10)
    }
    models['LightGBM'], best_params['LightGBM'], rmse_histories['LightGBM'], best_rmses['LightGBM'] = \
        train_and_track_rmse(lgb_model, lgb_dist, X_train, y_train, X_val, y_val, n_iter)

    # ---------------- XGBoost ----------------
    xgb_model = xgb.XGBRegressor(random_state=42, verbosity=0)
    xgb_dist = {
        'n_estimators': randint(100, 1000),
        'learning_rate': uniform(0.01, 0.19),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4),
        'reg_alpha': uniform(0, 10),
        'reg_lambda': uniform(0, 10)
    }
    models['XGBoost'], best_params['XGBoost'], rmse_histories['XGBoost'], best_rmses['XGBoost'] = \
        train_and_track_rmse(xgb_model, xgb_dist, X_train, y_train, X_val, y_val, n_iter)

    # ---------------- GBDT ----------------
    gbdt_model = GradientBoostingRegressor(random_state=42)
    gbdt_dist = {
        'n_estimators': randint(100, 1000),
        'learning_rate': uniform(0.01, 0.19),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4)
    }
    models['GBDT'], best_params['GBDT'], rmse_histories['GBDT'], best_rmses['GBDT'] = \
        train_and_track_rmse(gbdt_model, gbdt_dist, X_train, y_train, X_val, y_val, n_iter)

    # ---------------- CatBoost ----------------
    cat_model = CatBoostRegressor(random_state=42, verbose=0)
    cat_dist = {
        'iterations': randint(200, 1000),
        'learning_rate': uniform(0.01, 0.19),
        'depth': randint(4, 10)
    }
    models['CatBoost'], best_params['CatBoost'], rmse_histories['CatBoost'], best_rmses['CatBoost'] = \
        train_and_track_rmse(cat_model, cat_dist, X_train, y_train, X_val, y_val, n_iter)

    # ---------------- AdaBoost ----------------
    ada_model = AdaBoostRegressor(random_state=42)
    ada_dist = {
        'n_estimators': randint(50, 500),
        'learning_rate': uniform(0.01, 0.99)
    }
    models['AdaBoost'], best_params['AdaBoost'], rmse_histories['AdaBoost'], best_rmses['AdaBoost'] = \
        train_and_track_rmse(ada_model, ada_dist, X_train, y_train, X_val, y_val, n_iter)

    return models, best_params, rmse_histories, best_rmses

# ===================== 4. 绘制 RMSE 迭代趋势图 =====================
def plot_rmse_curve(rmse_histories, best_rmses, result_dir):
    plt.figure(figsize=(13, 6))

    for idx, name in enumerate(MODEL_NAMES):
        rmses = rmse_histories[name]
        steps = np.arange(1, len(rmses)+1)
        best_idx = np.argmin(rmses)
        best_val = best_rmses[name]

        plt.plot(steps, rmses, color=COLOR_PALETTE[idx], label=name, linewidth=2)
        plt.scatter(best_idx+1, best_val, color='red', s=60, zorder=5)
        plt.annotate(f'{best_val:.3f}',
                     xy=(best_idx+1, best_val),
                     xytext=(best_idx+1, best_val+0.1),
                     ha='center', fontsize=9, color='red', fontweight='bold')

    plt.xlabel('Random Search Iteration')
    plt.ylabel('Validation RMSE')
    plt.title('RMSE Optimization Trend for All Models')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'rmse_optimization_curve.png'), dpi=DPI, bbox_inches='tight')
    plt.savefig(os.path.join(result_dir, 'rmse_optimization_curve.eps'), dpi=DPI, bbox_inches='tight')
    plt.close()
    print("✅ RMSE 迭代趋势图已保存！")

# ===================== 5. 保存最优模型 =====================
def save_best_models(models, scaler, features, train_medians, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, os.path.join(model_dir, f'{name}_best.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(features, os.path.join(model_dir, 'features.pkl'))
    joblib.dump(train_medians, os.path.join(model_dir, 'train_medians.pkl'))
    joblib.dump(True, os.path.join(model_dir, 'use_scaled.pkl'))
    print(f"✅ 最优模型已保存至：{model_dir}")

# ===================== 6. 输出最优参数 =====================
def print_best_params(best_params):
    print("\n" + "="*60)
    print("📋 最优参数")
    print("="*60)
    for name, params in best_params.items():
        print(f"\n{name}: {params}")

# ===================== 主函数 =====================
def main():
    train_data_path = r'D:/22031031data.csv'
    model_dir = 'power_prediction_models_T2026'
    result_dir = 'training_results_T2026'
    os.makedirs(result_dir, exist_ok=True)

    X_train, y_train, X_val, y_val, features, scaler, train_medians = load_and_prepare_data(train_data_path)
    models, best_params, rmse_histories, best_rmses = train_all_models(X_train, y_train, X_val, y_val)

    print_best_params(best_params)
    plot_rmse_curve(rmse_histories, best_rmses, result_dir)
    save_best_models(models, scaler, features, train_medians, model_dir)

    print("\n🎉 全部完成！")

if __name__ == "__main__":
    main()