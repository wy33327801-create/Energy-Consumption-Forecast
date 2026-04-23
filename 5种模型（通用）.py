import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from lightgbm import log_evaluation, early_stopping
import matplotlib.pyplot as plt
import joblib
import os

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号


# ---------------------- 1. 数据加载与准备 ----------------------
def load_and_prepare_data(train_path):
    """仅加载训练集数据并进行预处理"""
    print("加载训练集数据...")
    # 读取数据
    df_train = pd.read_csv(
        train_path,
        low_memory=False,
        names=["can速度", "加速度", "电机扭矩", "电机转速", "电机控制器母线电压",
               "电机控制器母线电流", "电机控制器温度", "总电流", "车内温度",
               "车外温度", "功率", "soc值(%)1", "标签"]
    )

    # 打印数据集基本信息
    print(f"训练集样本数: {len(df_train)}")

    # 定义输入特征和目标变量
    features = ['can速度', '加速度', '电机扭矩', '电机转速', '车内温度', '车外温度']
    target = '功率'

    # 检查必要列是否存在
    def check_columns(df, df_name):
        missing_cols = [col for col in features + [target] if col not in df.columns]
        if missing_cols:
            raise ValueError(f"{df_name}中缺少必要的列: {missing_cols}")

    check_columns(df_train, "训练集")

    # 填充缺失值并转为float64
    df_train.fillna(value="0", inplace=True)
    df_train = df_train.astype(np.float64)

    # 从训练集中划分训练子集和验证子集（8:2比例）
    X = df_train[features].copy()
    y = df_train[target].copy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    # 处理缺失值（使用中位数填充）
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    y_train = y_train.fillna(y_train.median())

    # 验证集使用训练集的中位数填充，避免数据泄露
    X_val = X_val.fillna(train_medians)
    y_val = y_val.fillna(y_train.median())

    # 归一化处理
    use_scaled = True
    scaler = None
    if use_scaled:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_train = pd.DataFrame(X_train_scaled, columns=features)
        X_val = pd.DataFrame(X_val_scaled, columns=features)

    return X_train, y_train, X_val, y_val, features, scaler, train_medians, use_scaled


# ---------------------- 2. 模型训练 ----------------------
def train_models(X_train, y_train, X_val, y_val, features):
    """训练五种模型并返回模型和预测结果"""
    models = {}
    predictions = {}

    # 2.1 LightGBM模型
    print("\n" + "-" * 30)
    print("训练LightGBM模型...")
    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

    lgb_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'max_depth': 8,
        'num_leaves': 31,
        'verbose': -1
    }
    callbacks = [log_evaluation(period=100), early_stopping(stopping_rounds=50)]
    lgb_model = lgb.train(
        lgb_params,
        lgb_train,
        num_boost_round=1000,
        valid_sets=[lgb_train, lgb_val],
        valid_names=['训练子集', '验证子集'],
        callbacks=callbacks
    )

    models['LightGBM'] = lgb_model
    predictions['LightGBM'] = {
        'train': lgb_model.predict(X_train, num_iteration=lgb_model.best_iteration),
        'val': lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
    }

    # 2.2 XGBoost模型
    print("\n" + "-" * 30)
    print("训练XGBoost模型...")
    xgb_train = xgb.DMatrix(X_train, label=y_train)
    xgb_val = xgb.DMatrix(X_val, label=y_val)

    xgb_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'booster': 'gbtree',
        'learning_rate': 0.03,
        'max_depth': 8,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'verbosity': 0,
        'seed': 42
    }

    xgb_model = xgb.train(
        xgb_params,
        xgb_train,
        num_boost_round=1000,
        evals=[(xgb_train, '训练子集'), (xgb_val, '验证子集')],
        early_stopping_rounds=50,
        verbose_eval=100
    )

    models['XGBoost'] = xgb_model
    predictions['XGBoost'] = {
        'train': xgb_model.predict(xgb.DMatrix(X_train), iteration_range=(0, xgb_model.best_iteration)),
        'val': xgb_model.predict(xgb.DMatrix(X_val), iteration_range=(0, xgb_model.best_iteration))
    }

    # 2.3 CatBoost模型
    print("\n" + "-" * 30)
    print("训练CatBoost模型...")
    cat_model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.03,
        depth=8,
        loss_function='RMSE',
        eval_metric='RMSE',
        early_stopping_rounds=50,
        verbose=100,
        random_state=42,
    )

    cat_model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        use_best_model=True
    )

    models['CatBoost'] = cat_model
    predictions['CatBoost'] = {
        'train': cat_model.predict(X_train),
        'val': cat_model.predict(X_val)
    }

    # 2.4 AdaBoost模型
    print("\n" + "-" * 30)
    print("训练AdaBoost模型...")
    adaboost_model = AdaBoostRegressor(
        n_estimators=300,
        learning_rate=0.03,
        loss='exponential',
        random_state=42
    )

    adaboost_model.fit(X_train, y_train)
    models['AdaBoost'] = adaboost_model
    predictions['AdaBoost'] = {
        'train': adaboost_model.predict(X_train),
        'val': adaboost_model.predict(X_val)
    }

    # 2.5 GBDT模型（手动早停）
    print("\n" + "-" * 30)
    print("训练GBDT模型（手动早停）...")

    n_estimators_max = 1000
    early_stopping_rounds = 50
    best_val_rmse = float('inf')
    best_n_estimators = 1
    best_gbdt_model = None
    no_improve_rounds = 0

    for n_estimators in range(1, n_estimators_max + 1):
        temp_gbdt = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.8,
            max_features='sqrt',
            loss='squared_error',
            random_state=42,
            verbose=0
        )
        temp_gbdt.fit(X_train, y_train)
        y_val_pred = temp_gbdt.predict(X_val)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_n_estimators = n_estimators
            best_gbdt_model = temp_gbdt
            no_improve_rounds = 0
        else:
            no_improve_rounds += 1
            if no_improve_rounds >= early_stopping_rounds:
                print(f"早停于第{n_estimators}轮，最佳迭代次数：{best_n_estimators}")
                break

        if n_estimators % 100 == 0:
            print(f"迭代第{n_estimators}轮，当前验证集RMSE：{val_rmse:.4f}")

    models['GBDT'] = best_gbdt_model
    predictions['GBDT'] = {
        'train': best_gbdt_model.predict(X_train),
        'val': best_gbdt_model.predict(X_val)
    }

    return models, predictions


# ---------------------- 3. 模型评估 ----------------------
def evaluate_models(predictions, y_train, y_val):
    """计算并返回模型评估指标"""

    def calculate_metrics(y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        non_zero_mask = y_true != 0
        mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100 if np.any(
            non_zero_mask) else 0.0

        return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'R²': r2}

    metrics = {}
    for model_name in predictions:
        metrics[model_name] = {
            'train': calculate_metrics(y_train, predictions[model_name]['train']),
            'val': calculate_metrics(y_val, predictions[model_name]['val'])
        }

    # 打印评估结果
    print("\n" + "=" * 70)
    print("5个模型评估结果对比（训练子集vs验证子集）")
    print("=" * 70)
    for dataset in ['train', 'val']:
        dataset_name = '训练子集' if dataset == 'train' else '验证子集'
        print(f"\n【{dataset_name}指标】")
        print(f"{'模型':<12} {'RMSE':<12} {'MAE':<12} {'MAPE(%)':<12} {'R²':<12}")
        print("-" * 60)
        sorted_models = sorted(metrics.keys(), key=lambda x: metrics[x][dataset]['R²'], reverse=True)
        for model_name in sorted_models:
            m = metrics[model_name][dataset]
            print(f"{model_name:<12} {m['RMSE']:.4f}    {m['MAE']:.4f}    {m['MAPE']:.2f}      {m['R²']:.4f}")

    return metrics


# ---------------------- 4. 训练过程可视化 ----------------------
def visualize_training_results(metrics, predictions, y_train, y_val, features, models, result_dir):
    """生成训练过程中的可视化结果"""
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 4.1 评估指标对比图
    def plot_metrics_comparison(metric_name, title, higher_better=False):
        plt.figure(figsize=(12, 6))
        model_names = list(metrics.keys())
        train_values = [metrics[model]['train'][metric_name] for model in model_names]
        val_values = [metrics[model]['val'][metric_name] for model in model_names]

        x = np.arange(len(model_names))
        width = 0.35

        # 绘制柱状图
        train_bars = plt.bar(
            x - width / 2, train_values, width,
            label='Training Subset', alpha=0.8, color='#66B2FF'
        )
        val_bars = plt.bar(
            x + width / 2, val_values, width,
            label='Validation Subset', alpha=0.8, color='#99FF99'
        )

        # 添加数值标签
        def add_value_labels(bars, values):
            for bar, value in zip(bars, values):
                height = bar.get_height()
                y_pos = height + (max(values) * 0.005)
                value_str = f'{value:.4f}'
                x_pos = bar.get_x() + bar.get_width() / 2

                plt.text(
                    x_pos, y_pos, value_str,
                    ha='center', va='bottom',
                    fontsize=9, color='#333333'
                )

        add_value_labels(train_bars, train_values)
        add_value_labels(val_bars, val_values)

        # 标注最佳模型
        best_train_idx = np.argmax(train_values) if higher_better else np.argmin(train_values)
        best_val_idx = np.argmax(val_values) if higher_better else np.argmin(val_values)

        plt.text(
            best_train_idx - width / 2, train_values[best_train_idx] + (max(train_values) * 0.01),
            'Best', ha='center', va='bottom', color='red', fontweight='bold', fontsize=10
        )
        plt.text(
            best_val_idx + width / 2, val_values[best_val_idx] + (max(val_values) * 0.01),
            'Best', ha='center', va='bottom', color='red', fontweight='bold', fontsize=10
        )

        # 图表标注
        plt.xlabel('Model', fontsize=11)
        plt.ylabel(metric_name, fontsize=11)
        plt.title(title, fontsize=13, pad=20)
        plt.xticks(x, model_names, rotation=15)
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{metric_name}_对比图.eps'), format='eps',dpi=600)
        plt.savefig(os.path.join(result_dir, f'{metric_name}_对比图.png'),format='png',dpi=600)
        plt.close()

    # 绘制各指标对比图
    plot_metrics_comparison('RMSE', 'Comparison of RMSE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('MAE', 'Comparison of MAE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('MAPE', 'Comparison of MAPE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('R²', 'Comparison of R² Metrics Across Models', higher_better=True)

    # 4.2 预测值与实际值对比
    plt.figure(figsize=(16, 8))
    plot_samples = min(500, len(y_val))
    x = range(plot_samples)
    plt.plot(x, y_val[:plot_samples].values, 'k-', label='Actual Power', linewidth=2.5, alpha=0.9)

    styles = [('r', '-', 'o'), ('g', '-.', 's'), ('b', '--', '^'), ('m', '-', '*'), ('c', ':', 'X')]
    model_names = list(predictions.keys())
    used_styles = styles[:len(model_names)]

    for model_name, (color, linestyle, marker) in zip(model_names, used_styles):
        pred = predictions[model_name]['val'][:plot_samples]
        plt.plot(x, pred, color=color, linestyle=linestyle, marker=marker,
                 linewidth=2, label=f'{model_name}Forecast', alpha=0.8)

    plt.xlabel('Sample Index', fontsize=11)
    plt.ylabel('Power', fontsize=11)
    plt.title('Comparison Between Actual Power and Predictions of 5 Models', fontsize=13, pad=20)
    plt.legend(fontsize=10)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, '预测值与实际值对比.eps'), format='eps', dpi=600)
    plt.savefig(os.path.join(result_dir, '预测值与实际值对比.png'), format='png', dpi=600)
    plt.close()
 # 5.3 散点图对比：预测值 vs 实际值（测试集）
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Scatter Plot of Predicted Values vs. Actual Values (Comparison of 5 Models)', fontsize=16, y=0.98)
    axes_flat = axes.flatten()
    model_names = list(predictions.keys())

    for i, (model_name, ax) in enumerate(zip(model_names, axes_flat[:len(model_names)])):
        # 使用验证子集的预测结果，将'test'改为'val'
        y_pred = predictions[model_name]['val']
        # 散点图比较的是验证集的实际值和预测值
        ax.scatter(y_val, y_pred, alpha=0.5, s=30, color=f'C{i}')
        max_val = max(y_val.max(), y_pred.max())
        min_val = min(y_val.min(), y_pred.min())
        # 绘制参考线：y=x
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8)
        # 使用验证子集的R²值，将'test'改为'val'
        r2 = metrics[model_name]['val']['R²']
        ax.set_title(f'{model_name}\nValidation Set R²: {r2:.4f}', fontsize=11, pad=10)
        ax.set_xlabel('Actual Power', fontsize=10)
        ax.set_ylabel('Predicted Power', fontsize=10)
        ax.grid(alpha=0.3)

    # 隐藏最后一个空图
    axes_flat[-1].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(result_dir, '散点图对比.eps'), format='eps', dpi=600)
    plt.savefig(os.path.join(result_dir, '散点图对比.png'), format='png', dpi=600)
    plt.close()
    # 4.3 特征重要性对比
    plt.figure(figsize=(15, 8))
    try:
        importance_data = {}

        # LightGBM特征重要性
        lgb_importance = models['LightGBM'].feature_importance(importance_type='gain')
        importance_data['LightGBM'] = lgb_importance / np.sum(lgb_importance)

        # XGBoost特征重要性
        xgb_score = models['XGBoost'].get_score(importance_type='gain')
        xgb_importance = [xgb_score.get(f, 0) for f in features]
        importance_data['XGBoost'] = np.array(xgb_importance) / np.sum(xgb_importance)

        # CatBoost特征重要性
        cat_importance = models['CatBoost'].get_feature_importance()
        importance_data['CatBoost'] = cat_importance / np.sum(cat_importance)

        # GBDT特征重要性
        gbdt_importance = models['GBDT'].feature_importances_
        importance_data['GBDT'] = gbdt_importance / np.sum(gbdt_importance)

        # AdaBoost特征重要性
        if hasattr(models['AdaBoost'], 'feature_importances_'):
            ada_importance = models['AdaBoost'].feature_importances_
            importance_data['AdaBoost'] = ada_importance / np.sum(ada_importance)

        # 绘制多模型特征重要性对比
        x = np.arange(len(features))
        width = 0.15
        model_names = list(importance_data.keys())

        for i, model_name in enumerate(model_names):
            plt.bar(
                x + i * width - (len(model_names) - 1) * width / 2,
                importance_data[model_name],
                width,
                label=model_name
            )

        plt.xlabel('Feature', fontsize=12)
        plt.ylabel('Normalized Importance', fontsize=12)
        plt.title('Comparison of feature importance across models', fontsize=14, pad=20)
        plt.xticks(x, features, rotation=45, ha='right')
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, '特征重要性对比.eps'), format='eps', dpi=600)
        plt.savefig(os.path.join(result_dir, '特征重要性对比.png'), format='png', dpi=600)
        plt.close()
    except Exception as e:
        print(f"特征重要性可视化出错: {str(e)}")


    print(f"训练过程可视化结果已保存至: {result_dir}")


# ---------------------- 5. 模型保存 ----------------------
def save_models(models, scaler, features, train_medians, use_scaled, model_dir):
    """保存训练好的模型及相关参数"""
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # 保存各模型
    for model_name, model in models.items():
        if model_name in ['LightGBM', 'XGBoost']:
            model.save_model(os.path.join(model_dir, f'{model_name}.txt'))
        else:
            joblib.dump(model, os.path.join(model_dir, f'{model_name}.pkl'))

    # 保存归一化器（若启用）
    if use_scaled and scaler is not None:
        joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))

    # 保存特征列表和训练集中位数
    joblib.dump(features, os.path.join(model_dir, 'features.pkl'))
    joblib.dump(train_medians, os.path.join(model_dir, 'train_medians.pkl'))
    joblib.dump(use_scaled, os.path.join(model_dir, 'use_scaled.pkl'))

    print(f"所有模型及相关参数已保存至目录: {os.path.abspath(model_dir)}")


# ---------------------- 6. 模型解释性分析 ----------------------
def analyze_model_explainability(models, metrics, X_val, features, result_dir):
    """对表现最好的模型进行SHAP分析"""
    try:
        import shap

        # 选择表现最好的模型
        best_model_name = max(metrics.keys(), key=lambda x: metrics[x]['val']['R²'])
        best_model = models[best_model_name]
        print(f"\n使用{best_model_name}进行SHAP值分析...")

        # 创建SHAP解释器
        if best_model_name == 'LightGBM':
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_val)
        elif best_model_name == 'XGBoost':
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_val)
        elif best_model_name == 'CatBoost':
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_val)
        else:
            # 对于AdaBoost和GBDT使用KernelExplainer（采样加速）
            sample_size = min(100, len(X_val))
            explainer = shap.KernelExplainer(best_model.predict, X_val.sample(sample_size))
            shap_values = explainer.shap_values(X_val.sample(sample_size))

        # 绘制SHAP摘要图
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_val, feature_names=features, plot_type="bar")
        plt.title(f'{best_model_name}特征影响程度', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{best_model_name}_shap_summary.png'), dpi=300)
        plt.close()

        # 绘制单个样本的解释图
        plt.figure(figsize=(10, 6))
        sample_idx = 0  # 选择第一个验证样本
        if best_model_name in ['LightGBM', 'XGBoost', 'CatBoost']:
            shap.plots.waterfall(explainer.shap_values(X_val.iloc[sample_idx])[0], show=False)
        else:
            shap.plots.waterfall(explainer.shap_values(X_val.iloc[sample_idx])[0], show=False)
        plt.suptitle(f'样本{sample_idx}的预测解释（{best_model_name}）', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{best_model_name}_shap_waterfall.png'), dpi=300)
        plt.close()

    except ImportError:
        print("\n未安装shap库，跳过模型解释性分析。可通过`pip install shap`安装。")
    except Exception as e:
        print(f"SHAP分析出错: {str(e)}")


# ---------------------- 主函数 ----------------------
def main():
    # 配置参数
    train_data_path = r'D:/22031031data.csv'  # 仅使用该训练数据
    model_dir = 'power_prediction_models_T'
    result_dir = 'training_results_T'

    # 确保目录存在
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 加载和准备数据（仅使用训练集，并划分为训练子集和验证子集）
    X_train, y_train, X_val, y_val, features, scaler, train_medians, use_scaled = load_and_prepare_data(
        train_data_path
    )

    # 训练模型
    models, predictions = train_models(X_train, y_train, X_val, y_val, features)

    # 评估模型
    metrics = evaluate_models(predictions, y_train, y_val)

    # 可视化训练结果
    visualize_training_results(metrics, predictions, y_train, y_val, features, models, result_dir)

    # 模型解释性分析
    analyze_model_explainability(models, metrics, X_val, features, result_dir)

    # 保存模型
    save_models(models, scaler, features, train_medians, use_scaled, model_dir)

    # 导出评估指标
    metrics_df = pd.DataFrame()
    for model_name in metrics:
        # 训练子集指标
        train_metrics = metrics[model_name]['train'].copy()
        train_metrics['模型'] = model_name
        train_metrics['数据集'] = '训练子集'

        # 验证子集指标
        val_metrics = metrics[model_name]['val'].copy()
        val_metrics['模型'] = model_name
        val_metrics['数据集'] = '验证子集'

        metrics_df = pd.concat([metrics_df, pd.DataFrame([train_metrics, val_metrics])], ignore_index=True)

    metrics_df = metrics_df[['模型', '数据集', 'RMSE', 'MAE', 'MAPE', 'R²']]
    metrics_df.to_csv(os.path.join(result_dir, '模型评估指标.csv'), index=False, encoding='utf-8-sig')
    print(f"模型评估指标已导出至: {os.path.join(result_dir, '模型评估指标.csv')}")


if __name__ == "__main__":
    main()

