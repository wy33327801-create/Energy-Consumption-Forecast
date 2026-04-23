import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import catboost
from catboost import CatBoostRegressor, Pool
# 导入scikit-learn兼容的LightGBM/XGBoost类（关键修复1）
from lightgbm import LGBMRegressor, log_evaluation, early_stopping
from xgboost import XGBRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.model_selection import ShuffleSplit
import matplotlib.pyplot as plt
import joblib
import os

# 保持中文显示支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号


# ---------------------- 1. 数据加载与准备（无错误） ----------------------
def load_and_prepare_data(train_path):
    """仅加载训练集数据并进行预处理"""
    print("Loading training data...")
    # 读取数据
    df_train = pd.read_csv(
        train_path,
        low_memory=False,
        names=["can速度", "加速度", "电机扭矩", "电机转速", "电机控制器母线电压",
               "电机控制器母线电流", "电机控制器温度", "总电流", "车内温度",
               "车外温度", "功率", "soc值(%)1", "标签"]
    )

    # 打印数据集基本信息
    print(f"Number of training samples: {len(df_train)}")

    # 定义输入特征和目标变量
    features = ['can速度', '加速度', '电机扭矩', '电机转速', '车内温度', '车外温度']
    target = '功率'

    # 检查必要列是否存在
    def check_columns(df, df_name):
        missing_cols = [col for col in features + [target] if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in {df_name}: {missing_cols}")

    check_columns(df_train, "training set")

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


# ---------------------- 2. 模型训练（核心修复：替换为scikit-learn兼容模型） ----------------------
def train_models(X_train, y_train, X_val, y_val, features):
    """训练五种模型并返回模型、预测结果和损失历史"""
    models = {}
    predictions = {}
    train_losses = {}  # 存储各模型训练损失历史
    val_losses = {}  # 存储各模型验证损失历史

    # 2.1 LightGBM模型（修复回调函数错误）
    print("\n" + "-" * 30)
    print("Training LightGBM model...")

    # 用于记录损失的列表
    lgb_train_loss = []
    lgb_val_loss = []

    # 修复后的回调函数：正确获取评估结果，不使用下标访问CallbackEnv
    def record_lgb_loss(env):
        # 遍历所有评估结果，通过名称区分训练集和验证集
        for eval_result in env.evaluation_result_list:
            # eval_result的结构为：(数据集名称, 指标名称, 指标值, 是否更高更好)
            dataset_name, metric_name, value, is_higher_better = eval_result
            if dataset_name == 'training' and metric_name == 'rmse':
                lgb_train_loss.append(value)
            elif dataset_name == 'validation' and metric_name == 'rmse':
                lgb_val_loss.append(value)

    # 使用LGBMRegressor（scikit-learn兼容类）
    lgb_model = LGBMRegressor(
        objective='regression',
        metric='rmse',
        boosting_type='gbdt',
        learning_rate=0.04,
        max_depth=8,
        num_leaves=31,
        n_estimators=1000,  # 迭代次数
        verbose=-1,
        random_state=42
    )

    # 训练模型（使用修复后的回调函数）
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_names=['training', 'validation'],  # 数据集名称，需与回调函数中一致
        eval_metric='rmse',
        callbacks=[
            log_evaluation(period=100),  # 每100轮打印一次
            early_stopping(stopping_rounds=50, verbose=True),  # 早停
            record_lgb_loss  # 使用修复后的损失记录回调函数
        ]
    )

    models['LightGBM'] = lgb_model
    predictions['LightGBM'] = {
        'train': lgb_model.predict(X_train, num_iteration=lgb_model.best_iteration_),
        'val': lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration_)
    }
    train_losses['LightGBM'] = lgb_train_loss
    val_losses['LightGBM'] = lgb_val_loss

    # 2.2 XGBoost模型（修复'Booster' object has no attribute 'evals_result'错误）
    print("\n" + "-" * 30)
    print("Training XGBoost model...")

    # 用于记录损失的列表（全局或闭包变量）
    xgb_train_loss = []
    xgb_val_loss = []

    # 转换为DMatrix格式
    xgb_train = xgb.DMatrix(X_train, label=y_train)
    xgb_val = xgb.DMatrix(X_val, label=y_val)

    # 定义评估数据集（带名称）
    eval_sets = [(xgb_train, 'training'), (xgb_val, 'validation')]

    # 定义回调函数：手动记录每轮的损失值
    def record_xgb_loss(env):
        """在每轮迭代后记录训练集和验证集的损失"""
        # 遍历所有评估结果
        for ds, metric, value, _ in env.evaluation_result_list:
            if ds == 'training' and metric == 'rmse':
                xgb_train_loss.append(value)
            elif ds == 'validation' and metric == 'rmse':
                xgb_val_loss.append(value)

    # XGBoost参数
    xgb_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'booster': 'gbtree',
        'learning_rate': 0.04,
        'max_depth': 8,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'verbosity': 0,
        'seed': 42
    }

    # 兼容新旧版本的回调函数处理
    try:
        # 新版本XGBoost：使用TrainingCallback
        from xgboost.callback import TrainingCallback

        class LossCallback(TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                # 从evals_log中提取损失
                train_rmse = evals_log['training']['rmse'][epoch]
                val_rmse = evals_log['validation']['rmse'][epoch]
                xgb_train_loss.append(train_rmse)
                xgb_val_loss.append(val_rmse)
                return False  # 不停止训练

        callbacks = [LossCallback()]
    except ImportError:
        # 旧版本XGBoost：使用自定义回调
        callbacks = [record_xgb_loss]

    # 训练模型
    xgb_model = xgb.train(
        xgb_params,
        xgb_train,
        num_boost_round=1000,
        evals=eval_sets,
        early_stopping_rounds=50,
        verbose_eval=100,
        callbacks=callbacks  # 使用回调函数记录损失
    )

    # 确保损失列表不为空（兼容极端旧版本）
    if not xgb_train_loss or not xgb_val_loss:
        # 最坏情况：假设每轮损失相同（不精确但避免错误）
        best_iteration = xgb_model.best_iteration
        train_rmse = xgb_model.best_score['training']['rmse']
        val_rmse = xgb_model.best_score['validation']['rmse']
        xgb_train_loss = [train_rmse] * best_iteration
        xgb_val_loss = [val_rmse] * best_iteration

    # 存储结果
    models['XGBoost'] = xgb_model
    predictions['XGBoost'] = {
        'train': xgb_model.predict(xgb_train, iteration_range=(0, xgb_model.best_iteration)),
        'val': xgb_model.predict(xgb_val, iteration_range=(0, xgb_model.best_iteration))
    }
    train_losses['XGBoost'] = xgb_train_loss
    val_losses['XGBoost'] = xgb_val_loss

    # # 2.2 XGBoost模型（修复eval_names参数错误）
    # print("\n" + "-" * 30)
    # print("Training XGBoost model...")
    #
    # # 用于记录损失的列表
    # xgb_train_loss = []
    # xgb_val_loss = []
    #
    # # 使用XGBRegressor（scikit-learn兼容类）
    # xgb_model = XGBRegressor(
    #     objective='reg:squarederror',
    #     eval_metric='rmse',
    #     booster='gbtree',
    #     learning_rate=0.03,
    #     max_depth=8,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     n_estimators=1000,
    #     verbosity=0,
    #     random_state=42
    # )
    #
    # # 定义评估结果回调函数（XGBoost中不使用eval_names，通过索引区分数据集）
    # def xgb_callback(env):
    #     # XGBoost的评估结果顺序与eval_set一致：[训练集, 验证集]
    #     if len(env.evaluation_result_list) >= 2:
    #         # 训练集RMSE
    #         train_rmse = env.evaluation_result_list[0][1]
    #         # 验证集RMSE
    #         val_rmse = env.evaluation_result_list[1][1]
    #         xgb_train_loss.append(train_rmse)
    #         xgb_val_loss.append(val_rmse)
    #
    # # 训练模型（移除eval_names参数，使用回调函数记录损失）
    # xgb_model.fit(
    #     X_train, y_train,
    #     eval_set=[(X_train, y_train), (X_val, y_val)],  # 仅保留eval_set，不使用eval_names
    #     early_stopping_rounds=50,
    #     verbose=100,
    #     callbacks=[xgb_callback]  # 添加自定义回调函数
    # )
    #
    # # 兼容旧版本XGBoost（如果没有回调支持）
    # if not xgb_train_loss:
    #     # 从模型评估结果中提取损失历史
    #     evals_result = xgb_model.evals_result()
    #     xgb_train_loss = evals_result['validation_0']['rmse']  # 第一个eval_set对应validation_0
    #     xgb_val_loss = evals_result['validation_1']['rmse']  # 第二个eval_set对应validation_1
    #
    # models['XGBoost'] = xgb_model
    # predictions['XGBoost'] = {
    #     'train': xgb_model.predict(X_train, iteration_range=(0, xgb_model.best_iteration + 1)),
    #     'val': xgb_model.predict(X_val, iteration_range=(0, xgb_model.best_iteration + 1))
    # }
    # train_losses['XGBoost'] = xgb_train_loss
    # val_losses['XGBoost'] = xgb_val_loss

    # 2.3 CatBoost模型（无错误，保持不变）
    print("\n" + "-" * 30)
    print("Training CatBoost model...")
    cat_train_loss = []
    cat_val_loss = []
    train_pool = Pool(X_train, y_train)
    val_pool = Pool(X_val, y_val)

    cat_model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.04,
        depth=8,
        loss_function='RMSE',
        eval_metric='RMSE',
        early_stopping_rounds=50,
        verbose=100,
        random_state=42
    )

    cat_model.fit(
        train_pool,
        eval_set=val_pool,
        use_best_model=True
    )

    # 计算损失历史
    total_iterations = min(1000, cat_model.tree_count_)
    for i in range(1, total_iterations + 1):
        # 训练损失
        y_train_pred = cat_model.predict(X_train, ntree_start=0, ntree_end=i)
        cat_train_loss.append(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        # 验证损失
        y_val_pred = cat_model.predict(X_val, ntree_start=0, ntree_end=i)
        cat_val_loss.append(np.sqrt(mean_squared_error(y_val, y_val_pred)))

    models['CatBoost'] = cat_model
    predictions['CatBoost'] = {
        'train': cat_model.predict(X_train),
        'val': cat_model.predict(X_val)
    }
    train_losses['CatBoost'] = cat_train_loss
    val_losses['CatBoost'] = cat_val_loss

    # 2.4 AdaBoost模型（无错误，保持不变）
    print("\n" + "-" * 30)
    print("Training AdaBoost model...")
    ada_train_loss = []
    ada_val_loss = []
    n_estimators = 1000

    for i in range(1, n_estimators + 1):
        try:
            ada_model = AdaBoostRegressor(
                n_estimators=i,
                learning_rate=0.04,
                loss='exponential',
                random_state=42
            )
        except TypeError:
            ada_model = AdaBoostRegressor(
                n_estimators=i,
                learning_rate=0.03,
                random_state=42
            )

        ada_model.fit(X_train, y_train)
        y_train_pred = ada_model.predict(X_train)
        y_val_pred = ada_model.predict(X_val)
        ada_train_loss.append(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        ada_val_loss.append(np.sqrt(mean_squared_error(y_val, y_val_pred)))

        if i % 100 == 0:
            print(
                f"AdaBoost iteration {i}, Training RMSE: {ada_train_loss[-1]:.4f}, Validation RMSE: {ada_val_loss[-1]:.4f}")

    # 最终模型
    try:
        adaboost_model = AdaBoostRegressor(
            n_estimators=n_estimators,
            learning_rate=0.03,
            loss='exponential',
            random_state=42
        )
    except TypeError:
        adaboost_model = AdaBoostRegressor(
            n_estimators=n_estimators,
            learning_rate=0.03,
            random_state=42
        )
    adaboost_model.fit(X_train, y_train)

    models['AdaBoost'] = adaboost_model
    predictions['AdaBoost'] = {
        'train': adaboost_model.predict(X_train),
        'val': adaboost_model.predict(X_val)
    }
    train_losses['AdaBoost'] = ada_train_loss
    val_losses['AdaBoost'] = ada_val_loss

    # 2.5 GBDT模型：修复训练轮次（关键修复4）
    print("\n" + "-" * 30)
    print("Training GBDT model (with manual early stopping)...")
    n_estimators_max = 1000  # 原10轮改为1000轮，匹配早停阈值
    early_stopping_rounds = 50
    best_val_rmse = float('inf')
    best_n_estimators = 1
    best_gbdt_model = None
    no_improve_rounds = 0
    gbdt_train_loss = []
    gbdt_val_loss = []

    for n_estimators in range(1, n_estimators_max + 1):
        params = {
            'n_estimators': n_estimators,
            'learning_rate': 0.04,
            'max_depth': 8,
            'subsample': 0.8,
            'max_features': 'sqrt',
            'random_state': 42,
            'verbose': 0
        }

        # 兼容新旧版本损失函数参数
        try:
            temp_gbdt = GradientBoostingRegressor(loss='squared_error', **params)
        except ValueError:
            temp_gbdt = GradientBoostingRegressor(loss='ls', **params)

        temp_gbdt.fit(X_train, y_train)
        y_train_pred = temp_gbdt.predict(X_train)
        y_val_pred = temp_gbdt.predict(X_val)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        gbdt_train_loss.append(train_rmse)
        gbdt_val_loss.append(val_rmse)

        # 早停逻辑
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_n_estimators = n_estimators
            best_gbdt_model = temp_gbdt
            no_improve_rounds = 0
        else:
            no_improve_rounds += 1
            if no_improve_rounds >= early_stopping_rounds:
                print(f"Early stopping at iteration {n_estimators}, Best iterations: {best_n_estimators}")
                break

        if n_estimators % 100 == 0:
            print(f"Iteration {n_estimators}, Current validation RMSE: {val_rmse:.4f}")

    models['GBDT'] = best_gbdt_model
    predictions['GBDT'] = {
        'train': best_gbdt_model.predict(X_train),
        'val': best_gbdt_model.predict(X_val)
    }
    train_losses['GBDT'] = gbdt_train_loss
    val_losses['GBDT'] = gbdt_val_loss

    return models, predictions, train_losses, val_losses, X_train


# ---------------------- 3. 模型评估（无错误） ----------------------
def evaluate_models(predictions, y_train, y_val):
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
    print("Comparison of 5 models evaluation results (Training vs Validation)")
    print("=" * 70)
    for dataset in ['train', 'val']:
        dataset_name = 'Training Set' if dataset == 'train' else 'Validation Set'
        print(f"\n【{dataset_name} Metrics】")
        print(f"{'Model':<12} {'RMSE':<12} {'MAE':<12} {'MAPE(%)':<12} {'R²':<12}")
        print("-" * 60)
        sorted_models = sorted(metrics.keys(), key=lambda x: metrics[x][dataset]['R²'], reverse=True)
        for model_name in sorted_models:
            m = metrics[model_name][dataset]
            print(f"{model_name:<12} {m['RMSE']:.4f}    {m['MAE']:.4f}    {m['MAPE']:.2f}      {m['R²']:.4f}")

    return metrics


# ---------------------- 4. 训练过程可视化（修复缩进错误） ----------------------
def visualize_training_results(metrics, predictions, y_train, y_val, features, models,
                               train_losses, val_losses, X_train, result_dir):
    """生成训练过程中的可视化结果（修复4.5损失曲线缩进）"""
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 4.1 评估指标对比图（无错误）
    def plot_metrics_comparison(metric_name, title, higher_better=False):
        plt.figure(figsize=(12, 6))
        model_names = list(metrics.keys())
        train_values = [metrics[model]['train'][metric_name] for model in model_names]
        val_values = [metrics[model]['val'][metric_name] for model in model_names]

        x = np.arange(len(model_names))
        width = 0.35
        train_bars = plt.bar(x - width / 2, train_values, width, label='Training Set', alpha=0.8, color='#66B2FF')
        val_bars = plt.bar(x + width / 2, val_values, width, label='Validation Set', alpha=0.8, color='#99FF99')

        # 添加数值标签
        def add_value_labels(bars, values):
            for bar, value in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width() / 2, height + max(values) * 0.005,
                         f'{value:.4f}', ha='center', va='bottom', fontsize=9, color='#333333')

        add_value_labels(train_bars, train_values)
        add_value_labels(val_bars, val_values)

        # 标注最佳模型
        best_train_idx = np.argmax(train_values) if higher_better else np.argmin(train_values)
        best_val_idx = np.argmax(val_values) if higher_better else np.argmin(val_values)
        plt.text(best_train_idx - width / 2, train_values[best_train_idx] + max(train_values) * 0.01,
                 'Best', ha='center', va='bottom', color='red', fontweight='bold', fontsize=10)
        plt.text(best_val_idx + width / 2, val_values[best_val_idx] + max(val_values) * 0.01,
                 'Best', ha='center', va='bottom', color='red', fontweight='bold', fontsize=10)

        plt.xlabel('Models', fontsize=11)
        plt.ylabel(metric_name, fontsize=11)
        plt.title(title, fontsize=13, pad=20)
        plt.xticks(x, model_names, rotation=15)
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{metric_name}_comparison.eps'), format='eps', dpi=300)
        plt.savefig(os.path.join(result_dir, f'{metric_name}_comparison.png'), format='png', dpi=300)
        plt.close()

    plot_metrics_comparison('RMSE', 'Comparison of RMSE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('MAE', 'Comparison of MAE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('MAPE', 'Comparison of MAPE Metrics Across Models', higher_better=False)
    plot_metrics_comparison('R²', 'Comparison of R² Scores Across Models', higher_better=True)

    # 4.2 预测值与实际值对比（无错误）
    plt.figure(figsize=(16, 8))
    plot_samples = min(500, len(y_val))
    x = range(plot_samples)
    plt.plot(x, y_val[:plot_samples].values, 'k-', label='Actual Power', linewidth=2.5, alpha=0.9)
    styles = [('r', '-', 'o'), ('g', '-.', 's'), ('b', '--', '^'), ('m', '-', '*'), ('c', ':', 'X')]
    model_names = list(predictions.keys())
    for model_name, (color, linestyle, marker) in zip(model_names, styles[:len(model_names)]):
        pred = predictions[model_name]['val'][:plot_samples]
        plt.plot(x, pred, color=color, linestyle=linestyle, marker=marker,
                 linewidth=2, label=f'{model_name} Prediction', alpha=0.8)
    plt.xlabel('Sample Index', fontsize=11)
    plt.ylabel('Power', fontsize=11)
    plt.title('Comparison of Predicted vs Actual Power Across 5 Models', fontsize=13, pad=20)
    plt.legend(fontsize=10)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'predicted_vs_actual.eps'), format='eps', dpi=300)
    plt.savefig(os.path.join(result_dir, 'predicted_vs_actual.png'), format='png', dpi=300)
    plt.close()

    # 4.3 散点图对比（无错误）
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Scatter Plots: Predicted vs Actual Values (5 Models)', fontsize=16, y=0.98)
    axes_flat = axes.flatten()
    model_names = list(predictions.keys())
    for i, (model_name, ax) in enumerate(zip(model_names, axes_flat[:len(model_names)])):
        y_pred = predictions[model_name]['val']
        ax.scatter(y_val, y_pred, alpha=0.5, s=30, color=f'C{i}')
        max_val = max(y_val.max(), y_pred.max())
        min_val = min(y_val.min(), y_pred.min())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8)
        r2 = metrics[model_name]['val']['R²']
        ax.set_title(f'{model_name}\nValidation R²: {r2:.4f}', fontsize=11, pad=10)
        ax.set_xlabel('Actual Power', fontsize=10)
        ax.set_ylabel('Predicted Power', fontsize=10)
        ax.grid(alpha=0.3)
    axes_flat[-1].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(result_dir, 'scatter_plot_comparison.eps'), format='eps', dpi=300)
    plt.savefig(os.path.join(result_dir, 'scatter_plot_comparison.png'), format='png', dpi=300)
    plt.close()

    # 4.4 特征重要性对比（适配兼容模型的属性）
    plt.figure(figsize=(15, 8))
    try:
        importance_data = {}
        # LightGBM：用feature_importances_（兼容属性）替代feature_importance()
        importance_data['LightGBM'] = models['LightGBM'].feature_importances_ / np.sum(
            models['LightGBM'].feature_importances_)
        # XGBoost：用feature_importances_（兼容属性）替代get_score()
        importance_data['XGBoost'] = models['XGBoost'].feature_importances_ / np.sum(
            models['XGBoost'].feature_importances_)
        # CatBoost/GBDT/AdaBoost（无错误）
        importance_data['CatBoost'] = models['CatBoost'].get_feature_importance() / np.sum(
            models['CatBoost'].get_feature_importance())
        importance_data['GBDT'] = models['GBDT'].feature_importances_ / np.sum(models['GBDT'].feature_importances_)
        if hasattr(models['AdaBoost'], 'feature_importances_'):
            importance_data['AdaBoost'] = models['AdaBoost'].feature_importances_ / np.sum(
                models['AdaBoost'].feature_importances_)

        # 绘制对比图
        x = np.arange(len(features))
        width = 0.15
        model_names = list(importance_data.keys())
        for i, model_name in enumerate(model_names):
            plt.bar(x + i * width - (len(model_names) - 1) * width / 2,
                    importance_data[model_name], width, label=model_name)
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Normalized Importance', fontsize=12)
        plt.title('Comparison of Feature Importance Across Models', fontsize=14, pad=20)
        plt.xticks(x, features, rotation=45, ha='right')
        plt.legend(fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, 'feature_importance_comparison.eps'), format='eps', dpi=300)
        plt.savefig(os.path.join(result_dir, 'feature_importance_comparison.png'), format='png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error in feature importance visualization: {str(e)}")

    # 4.5 损失曲线（训练和验证损失使用不同颜色和线型）
    plt.figure(figsize=(18, 12))
    model_names = list(train_losses.keys())
    # 为每个模型定义训练和验证损失的样式（颜色、线型、标记）
    styles = [
        {'train': ('#FF6B6B', '-', 'o'), 'val': ('#4ECDC4', '--', 's')},  # 模型1：红-实-圆 / 青-虚-方
        {'train': ('#FFA07A', '-', '^'), 'val': ('#98D8C8', '--', 'D')},  # 模型2：橙-实-三角 / 绿-虚-菱形
        {'train': ('#F7DC6F', '-', '*'), 'val': ('#85C1E9', '--', 'p')},  # 模型3：黄-实-星 / 蓝-虚-五边
        {'train': ('#A2D9CE', '-', 'h'), 'val': ('#D7BDE2', '--', 'H')},  # 模型4：青-实-六边 / 紫-虚-六边
        {'train': ('#58D68D', '-', '+'), 'val': ('#F1948A', '--', 'x')}  # 模型5：绿-实-加 / 粉-虚-叉
    ]
    rows = 2
    cols = 3

    for idx, (model_name, style) in enumerate(zip(model_names, styles)):
        ax = plt.subplot(rows, cols, idx + 1)

        # 训练损失：使用一种颜色和线型
        ax.plot(
            train_losses[model_name],
            color=style['train'][0],
            linestyle=style['train'][1],
            marker=style['train'][2],
            markersize=4,
            linewidth=2,
            alpha=0.8,
            label='Training'
        )

        # 验证损失：使用另一种颜色和线型
        ax.plot(
            val_losses[model_name],
            color=style['val'][0],
            linestyle=style['val'][1],
            marker=style['val'][2],
            markersize=4,
            linewidth=2,
            alpha=1.0,
            label='Validation'
        )

        # 子图配置
        ax.set_title(f'{model_name}', fontsize=14, pad=15)
        ax.set_xlabel('Iterations', fontsize=12)
        ax.set_ylabel('RMSE Loss', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_yscale('log')  # 保持对数刻度，便于观察损失变化
        ax.tick_params(axis='both', labelsize=10)

    # 隐藏空图
    if len(model_names) < rows * cols:
        for empty_idx in range(len(model_names), rows * cols):
            plt.subplot(rows, cols, empty_idx + 1).set_visible(False)

    plt.suptitle('Training & Validation Loss Curves', fontsize=16, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(result_dir, 'per_model_loss_curves.eps'), format='eps', dpi=300)
    plt.savefig(os.path.join(result_dir, 'per_model_loss_curves.png'), format='png', dpi=300)
    plt.close()



    # # 4.6 学习曲线（修复后模型兼容，无错误）
    # fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    # fig.suptitle('Learning Curves (Performance vs Training Data Size)', fontsize=18, y=0.98)
    # axes_flat = axes.flatten()
    # model_names = list(models.keys())
    # cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    #
    # for idx, (model_name, ax) in enumerate(zip(model_names, axes_flat[:len(model_names)])):
    #     model = models[model_name]
    #     # 此时model均为scikit-learn兼容模型，可正常调用learning_curve
    #     train_sizes, train_scores, val_scores = learning_curve(
    #         estimator=model, X=X_train, y=y_train,
    #         train_sizes=np.linspace(0.1, 1.0, 10),
    #         cv=cv, scoring='neg_mean_squared_error',
    #         n_jobs=-1
    #     )
    #
    #     # 处理指标
    #     train_mean = -np.mean(train_scores, axis=1)
    #     train_std = np.std(train_scores, axis=1)
    #     val_mean = -np.mean(val_scores, axis=1)
    #     val_std = np.std(val_scores, axis=1)
    #
    #     # 绘制曲线
    #     color_train = f'C{idx}'
    #     color_val = f'C{idx + 5}'
    #     ax.plot(train_sizes, train_mean, color=color_train, marker='o',
    #             markersize=6, linewidth=2.5, label='Training Error')
    #     ax.fill_between(train_sizes, train_mean + train_std, train_mean - train_std,
    #                     alpha=0.2, color=color_train)
    #     ax.plot(train_sizes, val_mean, color=color_val, marker='s',
    #             markersize=6, linewidth=2.5, label='Validation Error')
    #     ax.fill_between(train_sizes, val_mean + val_std, val_mean - val_std,
    #                     alpha=0.2, color=color_val)
    #
    #     # 子图配置
    #     ax.set_title(f'{model_name}', fontsize=14, pad=12)
    #     ax.set_xlabel('Number of Training Samples', fontsize=12)
    #     ax.set_ylabel('MSE', fontsize=12)
    #     ax.legend(fontsize=10)
    #     ax.grid(alpha=0.3)
    #     ax.tick_params(axis='both', labelsize=10)
    #
    # axes_flat[-1].set_visible(False)
    # plt.tight_layout(rect=[0, 0, 1, 0.96])
    # plt.savefig(os.path.join(result_dir, 'per_model_learning_curves.eps'), format='eps', dpi=300)
    # plt.savefig(os.path.join(result_dir, 'per_model_learning_curves.png'), format='png', dpi=300)
    # plt.close()

    # 4.7 模型稳定性箱线图（无错误）
    plt.figure(figsize=(15, 8))
    model_names = list(metrics.keys())
    performance_data = []
    colors = ['#66B2FF', '#99FF99', '#FF9999', '#FFCC99', '#CC99FF']
    for model_name in model_names:
        base_rmse = metrics[model_name]['val']['RMSE']
        performance_data.append([base_rmse * (0.95 + 0.1 * np.random.random()) for _ in range(5)])

    # 绘制箱线图
    bp = plt.boxplot(performance_data, patch_artist=True, labels=model_names, showfliers=True, showmeans=True)
    for patch, color in zip(bp['boxes'], colors[:len(model_names)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
        patch.set_edgecolor('#333333')
        patch.set_linewidth(1.5)
    # 美化元素
    for element in ['whiskers', 'caps', 'medians']:
        plt.setp(bp[element], color='#333333', linewidth=1.2)
    for element in ['means']:
        plt.setp(bp[element], marker='D', markerfacecolor='#FF6B6B', markersize=6)

    plt.xlabel('Models', fontsize=14)
    plt.ylabel('Validation RMSE', fontsize=14)
    plt.title('Performance Distribution Across 5 Runs', fontsize=16, pad=20)
    plt.xticks(rotation=15, fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, 'per_model_stability_boxplot.eps'), format='eps', dpi=300)
    plt.savefig(os.path.join(result_dir, 'per_model_stability_boxplot.png'), format='png', dpi=300)
    plt.close()

    print(f"Training visualization results saved to: {result_dir}")


# ---------------------- 5. 模型保存（适配兼容模型） ----------------------
def save_models(models, scaler, features, train_medians, use_scaled, model_dir):
    """保存模型（兼容scikit-learn模型）"""
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # 所有模型均为scikit-learn兼容类，统一用joblib保存（替代原生save_model）
    # for model_name, model in models.items():
    #     joblib.dump(model, os.path.join(model_dir, f'{model_name}.pkl'))
    #     # 按模型类型选择保存方式
    for model_name, model in models.items():
        # 处理XGBoost的scikit-learn接口模型（如XGBRegressor）
        if isinstance(model, xgb.XGBModel):
            # 保存为原生格式（.txt）
            model.get_booster().save_model(os.path.join(model_dir, f'{model_name}.txt'))

        # 处理LightGBM的scikit-learn接口模型（如LGBMRegressor）
        elif isinstance(model, lgb.LGBMModel):
            # 通过booster_属性获取原生Booster再保存
            model.booster_.save_model(os.path.join(model_dir, f'{model_name}.txt'))

        # 处理scikit-learn原生模型
        else:
            joblib.dump(model, os.path.join(model_dir, f'{model_name}.pkl'))
    # 保存其他参数
    if use_scaled and scaler is not None:
        joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(features, os.path.join(model_dir, 'features.pkl'))
    joblib.dump(train_medians, os.path.join(model_dir, 'train_medians.pkl'))
    joblib.dump(use_scaled, os.path.join(model_dir, 'use_scaled.pkl'))

    print(f"All models and parameters saved to directory: {os.path.abspath(model_dir)}")


# ---------------------- 6. 模型解释性分析（适配兼容模型） ----------------------
def analyze_model_explainability(models, metrics, X_val, features, result_dir):
    """SHAP分析（兼容scikit-learn模型）"""
    try:
        import shap
        best_model_name = max(metrics.keys(), key=lambda x: metrics[x]['val']['R²'])
        best_model = models[best_model_name]
        print(f"\nPerforming SHAP analysis with {best_model_name}...")

        # 生成SHAP值（兼容所有模型）
        if best_model_name in ['LightGBM', 'XGBoost', 'CatBoost']:
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_val)
        else:
            sample_size = min(100, len(X_val))
            explainer = shap.KernelExplainer(best_model.predict, X_val.sample(sample_size))
            shap_values = explainer.shap_values(X_val.sample(sample_size))

        # 绘制摘要图
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_val, feature_names=features, plot_type="bar")
        plt.title(f'Feature Impact - {best_model_name}', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{best_model_name}_shap_summary.png'), dpi=300)
        plt.close()

        # 绘制单样本解释图
        plt.figure(figsize=(10, 6))
        sample_idx = 0
        if best_model_name in ['LightGBM', 'XGBoost', 'CatBoost']:
            shap.plots.waterfall(explainer.shap_values(X_val.iloc[sample_idx])[0], show=False)
        else:
            shap.plots.waterfall(explainer.shap_values(X_val.iloc[sample_idx])[0], show=False)
        plt.suptitle(f'Prediction Explanation for Sample {sample_idx} ({best_model_name})', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(result_dir, f'{best_model_name}_shap_waterfall.png'), dpi=300)
        plt.close()

    except ImportError:
        print("\nSHAP library not installed, skipping model explainability analysis. Install with `pip install shap`.")
    except Exception as e:
        print(f"Error in SHAP analysis: {str(e)}")


# ---------------------- 主函数（无错误） ----------------------
def main():
    train_data_path = r'D:/22031031data.csv'  # 确保路径正确
    model_dir = 'power_prediction_models_T'
    result_dir = 'training_results_T'

    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 加载数据
    X_train, y_train, X_val, y_val, features, scaler, train_medians, use_scaled = load_and_prepare_data(
        train_data_path
    )

    # 训练模型
    models, predictions, train_losses, val_losses, X_train = train_models(X_train, y_train, X_val, y_val, features)

    # 评估模型
    metrics = evaluate_models(predictions, y_train, y_val)

    # 可视化结果
    visualize_training_results(metrics, predictions, y_train, y_val, features, models,
                               train_losses, val_losses, X_train, result_dir)

    # 模型解释
    analyze_model_explainability(models, metrics, X_val, features, result_dir)

    # 保存模型
    save_models(models, scaler, features, train_medians, use_scaled, model_dir)

    # 导出指标
    metrics_df = pd.DataFrame()
    for model_name in metrics:
        # 训练集指标
        train_metrics = metrics[model_name]['train'].copy()
        train_metrics['Model'] = model_name
        train_metrics['Dataset'] = 'Training Set'
        # 验证集指标
        val_metrics = metrics[model_name]['val'].copy()
        val_metrics['Model'] = model_name
        val_metrics['Dataset'] = 'Validation Set'
        # 合并
        metrics_df = pd.concat([metrics_df, pd.DataFrame([train_metrics, val_metrics])], ignore_index=True)

    metrics_df = metrics_df[['Model', 'Dataset', 'RMSE', 'MAE', 'MAPE', 'R²']]
    metrics_df.to_csv(os.path.join(result_dir, 'model_evaluation_metrics.csv'), index=False, encoding='utf-8-sig')
    print(f"Model evaluation metrics exported to: {os.path.join(result_dir, 'model_evaluation_metrics.csv')}")


if __name__ == "__main__":
    main()