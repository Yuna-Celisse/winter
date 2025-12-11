# 导入pandas库，用于数据处理和分析
import pandas as pd
# 导入numpy库，用于数值计算
import numpy as np
# 导入随机森林回归模型，用于非线性预测
from sklearn.ensemble import RandomForestRegressor
# 导入线性回归模型，用于线性预测
from sklearn.linear_model import LinearRegression
# 导入日期时间处理库
from datetime import datetime, timedelta
# 导入警告库并忽略警告信息
import warnings
warnings.filterwarnings('ignore')

# ============ 第一步：加载数据 ============
print("正在加载数据...")
# 从附件1.csv读取用户行为数据（包含2024.7.11-2024.7.20的数据）
df = pd.read_csv('附件1.csv')

# 重命名列名，去掉英文注释部分，便于后续处理
df.columns = ['用户ID', '用户行为', '博主ID', '时间']

# ============ 第二步：数据预处理 ============
# 将时间列从字符串转换为日期时间格式
df['时间'] = pd.to_datetime(df['时间'])
# 提取日期部分（去掉具体时分秒），方便按天统计
df['日期'] = df['时间'].dt.date

# ============ 第三步：为每个博主构造每日统计特征 ============
# 说明：统计每个博主每天的观看数、点赞数、评论数、关注数
print("正在构造特征...")

# 获取数据中所有不重复的博主ID
bloggers = df['博主ID'].unique()
print(f"总博主数: {len(bloggers)}")

# 初始化结果列表，用于存储每个博主的预测结果
results_list = []

# 遍历每个博主，分别进行特征构造和预测
for blogger_id in bloggers:
    # 筛选出当前博主的所有行为数据
    blogger_data = df[df['博主ID'] == blogger_id].copy()
    
    # 按日期分组，先统计总行为数（占位用）
    daily_stats = blogger_data.groupby('日期').agg({
        '用户ID': 'count'  # 计数所有行为
    }).reset_index()
    daily_stats.columns = ['日期', 'total_actions']
    
    # 统计各类型行为的数量
    # 行为类型：1=观看, 2=点赞, 3=评论, 4=关注
    for action_type in [1, 2, 3, 4]:
        # 筛选出特定行为类型，按日期统计数量
        action_count = blogger_data[blogger_data['用户行为'] == action_type].groupby('日期').size()
        # 将统计结果映射到daily_stats，缺失值填充为0
        daily_stats[f'action_{action_type}'] = daily_stats['日期'].map(action_count).fillna(0)
    
    # 重命名列，使用更清晰的名称
    daily_stats.columns = ['日期', 'total_actions', 'views', 'likes', 'comments', 'follows']
    # 按日期排序，确保时间顺序正确
    daily_stats = daily_stats.sort_values('日期').reset_index(drop=True)
    
    # 如果该博主的数据少于2天，跳过（数据不足无法建模）
    if len(daily_stats) < 2:
        continue
    
    # 填充缺失的日期（某些天用户可能没有行为）
    # 生成从最早到最晚日期的完整日期序列
    date_range = pd.date_range(start=daily_stats['日期'].min(), end=daily_stats['日期'].max(), freq='D')
    # 将日期列转换为datetime格式
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    # 重新索引，缺失日期的数据填充为0
    daily_stats = daily_stats.set_index('日期').reindex(date_range, fill_value=0).reset_index()
    # 重新设置列名
    daily_stats.columns = ['日期', 'total_actions', 'views', 'likes', 'comments', 'follows']
    
    # ============ 第四步：构造滞后特征 ============
    # 目标：使用前一天的观看、点赞、评论数来预测当天的关注数
    if len(daily_stats) >= 3:  # 至少需要3天数据（2天用于训练）
        # 创建滞后特征：前一天的观看数
        daily_stats['views_lag1'] = daily_stats['views'].shift(1)
        # 创建滞后特征：前一天的点赞数
        daily_stats['likes_lag1'] = daily_stats['likes'].shift(1)
        # 创建滞后特征：前一天的评论数
        daily_stats['comments_lag1'] = daily_stats['comments'].shift(1)
        
        # 删除包含NaN的行（第一行会因为shift产生NaN）
        train_data = daily_stats.dropna()
        
        # 如果训练数据至少有2条记录
        if len(train_data) >= 2:
            # ============ 第五步：准备训练数据 ============
            # X：特征矩阵，包含前一天的观看、点赞、评论数
            X = train_data[['views_lag1', 'likes_lag1', 'comments_lag1']].values
            # y：目标变量，当天的新增关注数
            y = train_data['follows'].values
            
            # ============ 第六步：选择模型 ============
            # 如果训练数据≥5条，使用随机森林（非线性模型）
            if len(train_data) >= 5:
                model = RandomForestRegressor(n_estimators=50, max_depth=3, random_state=42)
            # 否则使用线性回归（数据少时避免过拟合）
            else:
                model = LinearRegression()
            
            try:
                # ============ 第七步：训练模型 ============
                # 使用历史数据拟合模型
                model.fit(X, y)
                
                # ============ 第八步：提取预测函数 ============
                # 如果是线性回归模型
                if isinstance(model, LinearRegression):
                    # 获取截距项（常数项）
                    intercept = model.intercept_
                    # 获取各特征的系数
                    coef = model.coef_
                    # 构造预测函数表达式：y = β0 + β1*x1 + β2*x2 + β3*x3
                    func_expr = f"新增关注 = {intercept:.2f} + {coef[0]:.4f}*观看 + {coef[1]:.4f}*点赞 + {coef[2]:.4f}*评论"
                # 如果是随机森林模型
                else:
                    # 获取各特征的重要性（衡量特征对预测的贡献）
                    importance = model.feature_importances_
                    # 显示特征重要性信息
                    func_expr = f"特征重要性[观看:{importance[0]:.3f}, 点赞:{importance[1]:.3f}, 评论:{importance[2]:.3f}] (随机森林模型)"
                
                # ============ 第九步：预测未来一天（2024-07-21） ============
                # 获取最后一天（2024-07-20）的观看数
                last_views = daily_stats['views'].iloc[-1]
                # 获取最后一天的点赞数
                last_likes = daily_stats['likes'].iloc[-1]
                # 获取最后一天的评论数
                last_comments = daily_stats['comments'].iloc[-1]
                
                # 将最后一天的特征组织成预测输入
                future_X = np.array([[last_views, last_likes, last_comments]])
                # 使用模型预测次日的新增关注数
                predicted_follow = model.predict(future_X)[0]
                # 确保预测值非负，并四舍五入为整数
                predicted_follow = max(0, int(round(predicted_follow)))
                
                # ============ 第十步：保存结果 ============
                # 将当前博主的预测结果添加到结果列表
                results_list.append({
                    '博主ID': blogger_id,  # 博主的唯一标识
                    '预测新增关注': predicted_follow,  # 预测的新增关注数
                    '训练样本数': len(train_data),  # 用于训练的样本数量
                    '预测函数': func_expr,  # 预测函数表达式或特征重要性
                    '最后观看': int(last_views),  # 输入特征：观看数
                    '最后点赞': int(last_likes),  # 输入特征：点赞数
                    '最后评论': int(last_comments)  # 输入特征：评论数
                })
            except:
                # 如果模型训练或预测出错，跳过该博主
                pass

# ============ 第十一步：排序并找出前5名 ============
# 将结果列表转换为DataFrame
results_df = pd.DataFrame(results_list)
# 按预测新增关注数降序排序
results_df = results_df.sort_values('预测新增关注', ascending=False)
# 取前5名博主
top5 = results_df.head(5)

# ============ 第十二步：输出结果 ============
# 输出分隔线
print("\n" + "="*60)
print("2024年7月21日预测新增关注数排名前5的博主:")
print("="*60)
# 遍历前5名博主，输出详细信息
for idx, (rank, row) in enumerate(top5.iterrows(), 1):
    # 输出排名、博主ID和预测值
    print(f"排名 {idx}: 博主ID {row['博主ID']}, 预测新增关注: {row['预测新增关注']}")
    # 输出用于预测的输入特征
    print(f"  输入特征: 观看={row['最后观看']}, 点赞={row['最后点赞']}, 评论={row['最后评论']}")
    # 输出预测函数或特征重要性
    print(f"  预测函数: {row['预测函数']}")
    print()

# 输出表格格式的结果
print("="*60)
print("表1 问题1结果")
print("="*60)
print("排名\t博主ID\t新增关注数")
# 遍历前5名，输出简洁的表格
for idx, (rank, row) in enumerate(top5.iterrows(), 1):
    print(f"{idx}\t{row['博主ID']}\t{row['预测新增关注']}")