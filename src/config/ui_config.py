TIME_FORMATS = (
     "%Y-%m-%d %H:%M:%S",
     "%Y-%m-%d %H:%M",
     "%Y/%m/%d %H:%M:%S",
     "%Y/%m/%d %H:%M",
     "%Y-%m-%d",
     "%Y/%m/%d",
     "%Y%m%d%H%M%S",
     "%Y%m%d"
)

FREQ_LABELS = {
     "自动识别": None,
     "15分钟": "15min",
     "30分钟": "30min",
     "1小时": "1h",
     "1天": "1d"
}

GLOBAL_PRE_OPTIONS = [
     "补全标准连续时间索引",
     "重复时间戳去重，冲突值标记NaN",
     "剔除大面积缺失时段",
     "单点毛刺IQR过滤插值",
     "剔除连续故障异常段",
     "保留异常、新增is_special_event标记",
     "统一时区UTC+8，去除夏令时",
     "负荷一阶差分（ARIMA）"
]

COL_FILL_OPTIONS = [
     "保留NaN",
     "线性时序插值",
     "向下填充(ffill)",
     "向上填充(bfill)",
     "相似日同期填充（负荷）",
     "KNN时序填充（气象）",
     "众数填充",
     "中位数填充",
     "均值填充",
     "删除缺失行"
]

SCALER_LABELS = {
     "zscore": "Z-score 标准化（训练段拟合）",
     "minmax": "Min-Max 归一化（训练段拟合）",
     "none": "不做缩放"
}

SPLIT_MODE_LABELS = {
     "ratio": "按比例切分（可能跨天截断）",
     "day": "按整日界切分（不切断当天）",
     "time": "按指定时间点切分"
}

MODEL_PARAM_SPEC = {
     "LSTM": [
          dict(key="seq_len", label="输入序列长度", kind="int", default=24, min_v=1, max_v=720, step=1,
               help="回看多少个时间步（lookback 窗口）"),
          dict(key="hidden_size", label="隐藏层维度", kind="int", default=64, min_v=8, max_v=512, step=8),
          dict(key="num_layers", label="LSTM 层数", kind="int", default=1, min_v=1, max_v=4, step=1,
               help=">1 时为堆叠 LSTM，层间自动启用 dropout"),
          dict(key="bidirectional", label="双向 LSTM（BiLSTM）", kind="bool", default=False,
               help="在窗口内双向编码；预测只用到窗口内的历史，不会看到未来"),
          dict(key="dropout", label="Dropout", kind="float", default=0.0, min_v=0.0, max_v=0.6,
               step=0.05, fmt="%.2f", help="同时作用于 LSTM 输出与全连接头"),
          dict(key="activation", label="激活函数", kind="select",
               options=["relu", "tanh", "leaky_relu", "gelu", "linear"], default="relu"),
          dict(key="fc_layers", label="额外全连接层数", kind="int", default=0, min_v=0, max_v=2, step=1,
               help="0 表示只有输出层"),
          dict(key="fc_units", label="全连接层宽度", kind="int", default=64, min_v=8, max_v=512, step=8),
          dict(key="epochs", label="训练轮数", kind="int", default=30, min_v=1, max_v=500, step=1,
               help="配合小批量训练，30 轮通常已可用"),
          dict(key="batch_size", label="批大小", kind="int", default=64, min_v=8, max_v=1024, step=8),
          dict(key="lr", label="学习率", kind="float", default=0.001, min_v=1e-5, max_v=0.5,
               step=0.0005, fmt="%.5f", help="SGD 建议 ≥0.02；Adam/AdamW 取 1e-3 附近"),
          dict(key="optimizer", label="优化器", kind="select",
               options=["Adam", "AdamW", "SGD", "RMSprop"], default="Adam"),
          dict(key="loss", label="损失函数", kind="select",
               options=["MSE", "MAE", "Huber"], default="MSE",
               help="MAE 对负荷尖峰更稳健；Huber 介于两者之间"),
          dict(key="huber_delta", label="Huber delta", kind="float", default=1.0, min_v=0.1, max_v=10.0,
               step=0.1, fmt="%.2f", help="仅损失函数选 Huber 时生效"),
          dict(key="weight_decay", label="L2 正则化系数", kind="float", default=0.0, min_v=0.0, max_v=0.1,
               step=0.001, fmt="%.4f", help="写入优化器 weight_decay"),
          dict(key="lr_scheduler", label="学习率调度", kind="select",
               options=["无", "ReduceLROnPlateau", "余弦退火", "StepLR"], default="无"),
          dict(key="out_steps", label="预测输出步数", kind="int", default=1, min_v=1, max_v=168, step=1,
               help="1=单步预测；>1=一次输出多步，按块滚动评估"),
          dict(key="patience", label="早停耐心值（0=关闭）", kind="int", default=10, min_v=0, max_v=50, step=1,
               help="验证损失连续 N 轮无改善即停止，并回滚到最优权重"),
          dict(key="val_ratio", label="验证集比例", kind="float", default=0.15, min_v=0.0, max_v=0.40,
               step=0.05, fmt="%.2f", help="从训练段末尾按时间顺序切出的验证集比例")
     ],
     "LightGBM": [
          dict(key="n_estimators", label="树数量", kind="int", default=200, min_v=10, max_v=3000, step=10),
          dict(key="max_depth", label="最大深度（-1 不限）", kind="int", default=6, min_v=-1, max_v=15, step=1),
          dict(key="learning_rate", label="学习率", kind="float", default=0.05, min_v=0.001, max_v=0.5,
               step=0.01, fmt="%.4f")
     ],
     "SVM": [
          dict(key="kernel", label="核函数", kind="select", options=["rbf", "linear", "poly"], default="rbf"),
          dict(key="C", label="惩罚系数 C", kind="float", default=1.0, min_v=0.01, max_v=100.0,
               step=0.1, fmt="%.2f"),
          dict(key="gamma", label="gamma", kind="float", default=0.1, min_v=0.001, max_v=10.0,
               step=0.01, fmt="%.3f")
     ],
     "ARIMA": [
          dict(key="order_p", label="p（AR 阶数）", kind="int", default=2, min_v=0, max_v=10, step=1),
          dict(key="order_d", label="d（差分阶数）", kind="int", default=1, min_v=0, max_v=2, step=1),
          dict(key="order_q", label="q（MA 阶数）", kind="int", default=2, min_v=0, max_v=10, step=1)
     ]
}
