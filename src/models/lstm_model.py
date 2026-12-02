# -*- coding: utf-8 -*-
"""LSTM 模型：可配置网络结构 / 优化器 / 损失 / 学习率调度 + 验证集早停 + 多步输出。

支持参数（均可从前端传入，缺省即为原来的行为）：
- 结构：num_layers（堆叠层数）、dropout、bidirectional（双向）、
  activation（激活）、fc_layers / fc_units（全连接头）
- 优化：optimizer（Adam/AdamW/SGD/RMSprop）、lr、weight_decay（L2）
- 损失：loss（MSE/MAE/Huber）、huber_delta
- 调度：lr_scheduler（无/ReduceLROnPlateau/余弦退火/StepLR）
- 输出：out_steps（预测输出步数，1=单步）
- 早停：patience、val_ratio、min_delta、refit_full

训练策略：阶段一用验证集挑最优轮次并早停，阶段二按最优轮次在完整训练窗口重训。
"""

import numpy as np
import torch
import torch.nn as nn

from .base_model import BaseModel

SEED = 42

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "gelu": nn.GELU,
    "linear": nn.Identity,
}


class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0,
                bidirectional=False, activation="relu", fc_layers=0, fc_units=64,
                out_steps=1):
        super().__init__()
        # hidden_size 支持 int（各层同宽）或 list（逐层宽度，如 [128, 64]）
        if isinstance(hidden_size, (list, tuple)):
            hidden = [int(h) for h in hidden_size]
        else:
            hidden = [int(hidden_size)] * int(num_layers)
        hidden = hidden[:max(1, int(num_layers))]
        while len(hidden) < int(num_layers):
            hidden.append(hidden[-1])
        self.hidden_dims = hidden
        num_layers = len(hidden)
        # 逐层宽度需要各层独立建 LSTM（nn.LSTM 的 hidden_size 只能是 int）
        lstm_dropout = float(dropout) if num_layers > 1 else 0.0
        layers, d_in = [], int(input_size)
        for hsz in hidden:
            layers.append(nn.LSTM(d_in, hsz, batch_first=True, num_layers=1,
                                  dropout=0.0, bidirectional=bidirectional))
            d_in = hsz * (2 if bidirectional else 1)
        self.lstm_layers = nn.ModuleList(layers)
        self.inter_dropout = nn.Dropout(lstm_dropout)
        h_out = d_in
        act = _ACTIVATIONS.get(activation, nn.ReLU)
        self.act = act()
        self.dropout = nn.Dropout(float(dropout))
        blocks = []
        d_in = h_out
        for _ in range(int(fc_layers)):
            blocks += [nn.Linear(d_in, fc_units), act(), nn.Dropout(float(dropout))]
            d_in = fc_units
        self.fc = nn.Sequential(*blocks) if blocks else nn.Identity()
        self.head = nn.Linear(d_in, out_steps)

    def forward(self, x):
        out = x
        n = len(self.lstm_layers)
        for i, layer in enumerate(self.lstm_layers):
            out, _ = layer(out)
            if i < n - 1:
                out = self.inter_dropout(out)
        h = self.dropout(out[:, -1, :])
        h = self.fc(self.act(h))
        return self.head(h)


class LSTMModel(BaseModel):
    # ------------------------------------------------------------------ 训练
    def fit(self, X_train, y_train):
        p = self.params
        seq_len = int(p.get("seq_len", 24))
        hidden_size = int(p.get("hidden_size", 64))
        num_layers = int(p.get("num_layers", 1))
        hidden_sizes = p.get("hidden_sizes")
        if hidden_sizes:
            # 逐层宽度优先：长度即实际层数
            hidden_sizes = [int(h) for h in list(hidden_sizes)][:max(1, num_layers)]
            num_layers = len(hidden_sizes)
        else:
            hidden_sizes = [hidden_size] * max(1, num_layers)
        dropout = float(p.get("dropout", 0.0))
        bidirectional = bool(p.get("bidirectional", False))
        activation = str(p.get("activation", "relu"))
        fc_layers = int(p.get("fc_layers", 0))
        fc_units = int(p.get("fc_units", 64))
        out_steps = int(p.get("out_steps", 1))

        epochs = int(p.get("epochs", 30))
        lr = float(p.get("lr", 0.001))
        batch_size = int(p.get("batch_size", 64))
        optimizer_name = str(p.get("optimizer", "Adam"))
        loss_name = str(p.get("loss", "MSE"))
        huber_delta = float(p.get("huber_delta", 1.0))
        weight_decay = float(p.get("weight_decay", 0.0))
        scheduler_name = str(p.get("lr_scheduler", "无"))

        patience = int(p.get("patience", 10))
        val_ratio = float(p.get("val_ratio", 0.15))
        min_delta = float(p.get("min_delta", 1e-4))
        refit_full = bool(p.get("refit_full", True))

        self.seq_len = seq_len
        self.out_steps = max(1, out_steps)
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_sizes = list(hidden_sizes)

        X, y = self.build_seq(X_train, y_train, seq_len, self.out_steps)
        if len(X) < 5:
            raise ValueError(f"可用序列样本仅 {len(X)} 条，无法划分训练/验证集")

        n_val = int(round(len(X) * val_ratio)) if val_ratio > 0 else 0
        n_val = max(0, min(n_val, len(X) - 2))
        split = len(X) - n_val

        Xt = torch.from_numpy(np.ascontiguousarray(X)).float()
        yt = torch.from_numpy(np.ascontiguousarray(y)).float()

        history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
        early_stopped = False
        best_epoch, best_val = 0, None

        def make_net():
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            return LSTMNet(X.shape[-1], list(hidden_sizes),
                           num_layers=num_layers, dropout=dropout,
                           bidirectional=bidirectional, activation=activation,
                           fc_layers=fc_layers, fc_units=fc_units, out_steps=self.out_steps)

        def make_loss():
            if loss_name == "MAE":
                return nn.L1Loss()
            if loss_name == "Huber":
                return nn.SmoothL1Loss(beta=huber_delta)
            return nn.MSELoss()

        def make_opt(net):
            if optimizer_name == "AdamW":
                return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            if optimizer_name == "SGD":
                return torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
            if optimizer_name == "RMSprop":
                return torch.optim.RMSprop(net.parameters(), lr=lr, weight_decay=weight_decay)
            return torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

        def train_loop(Xa, ya, Xv=None, yv=None, max_epochs=epochs, wait=0, phase="val"):
            net = make_net()
            opt = make_opt(net)
            loss_fn = make_loss()
            sched = None
            if scheduler_name == "ReduceLROnPlateau":
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt, mode="min", factor=0.5, patience=max(2, wait // 2 if wait else 3))
            elif scheduler_name == "余弦退火":
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs))
            elif scheduler_name == "StepLR":
                sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

            bs = max(1, min(batch_size, len(Xa)))
            hist = {"epoch": [], "train_loss": [], "val_loss": [], "lr": []}
            best_state, b_val, b_epoch, bad = None, float("inf"), 0, 0
            stopped = 0
            last_val = float("inf")

            def emit(epoch, train_loss, val_loss=None):
                """把本轮训练状态推给前端（回调异常绝不影响训练本身）。"""
                cb = getattr(self, "progress_cb", None)
                if cb is None:
                    return
                try:
                    cb({"phase": phase, "epoch": epoch, "total": max_epochs,
                        "train_loss": float(train_loss),
                        "val_loss": None if val_loss is None else float(val_loss),
                        "lr": float(opt.param_groups[0]["lr"]),
                        "best_val": None if best_state is None else float(b_val),
                        "best_epoch": int(b_epoch),
                        "stopped_early": bool(wait > 0 and bad >= wait)})
                except Exception:
                    pass

            for epoch in range(1, max_epochs + 1):
                net.train()
                perm = torch.randperm(len(Xa))
                total = 0.0
                for i in range(0, len(Xa), bs):
                    idx = perm[i:i + bs]
                    opt.zero_grad()
                    loss = loss_fn(net(Xa[idx]), ya[idx])
                    loss.backward()
                    opt.step()
                    total += float(loss.item()) * len(idx)
                train_loss = total / max(len(Xa), 1)

                hist["epoch"].append(epoch)
                hist["train_loss"].append(train_loss)
                hist["lr"].append(float(opt.param_groups[0]["lr"]))

                if Xv is None or len(Xv) == 0:
                    hist["val_loss"].append(None)
                    stopped = epoch
                    emit(epoch, train_loss, None)
                    if sched is not None:
                        if scheduler_name == "ReduceLROnPlateau":
                            sched.step(train_loss)
                        else:
                            sched.step()
                    continue

                net.eval()
                with torch.no_grad():
                    v_loss = float(loss_fn(net(Xv), yv).item())
                last_val = v_loss
                hist["val_loss"].append(v_loss)
                stopped = epoch

                if v_loss < b_val - min_delta:
                    b_val, b_epoch, bad = v_loss, epoch, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1

                if sched is not None:
                    if scheduler_name == "ReduceLROnPlateau":
                        sched.step(v_loss)
                    else:
                        sched.step()

                emit(epoch, train_loss, v_loss)

                if wait > 0 and bad >= wait:
                    break

            if best_state is not None:
                net.load_state_dict(best_state)
            return net, (None if best_state is None else b_val), b_epoch, stopped, hist

        # ---------------- 阶段一：带验证集，挑最优轮次 ----------------
        if n_val > 0:
            net1, best_val, best_epoch, trained_epochs, history = train_loop(
                Xt[:split], yt[:split], Xt[split:], yt[split:], max_epochs=epochs, wait=patience)
            early_stopped = bool(patience > 0 and trained_epochs < epochs)

            if refit_full and best_epoch > 0:
                self.net, _, _, _, _ = train_loop(Xt, yt, max_epochs=best_epoch, phase="refit")
                final_epochs = best_epoch
            else:
                self.net, final_epochs = net1, trained_epochs
        else:
            self.net, _, _, trained_epochs, history = train_loop(Xt, yt, max_epochs=epochs, phase="train")
            best_val, best_epoch, final_epochs = None, 0, epochs

        self.history = history
        self.best_epoch = best_epoch if best_epoch else trained_epochs
        self.best_val_loss = best_val
        self.trained_epochs = trained_epochs
        self.final_epochs = final_epochs
        self.refit_full = bool(n_val > 0 and refit_full and best_epoch > 0)
        self.early_stopped = early_stopped
        self.n_train_samples = split if n_val else len(X)
        self.n_val_samples = n_val
        self.loss_name = loss_name
        self.optimizer_name = optimizer_name
        self.scheduler_name = scheduler_name

        self.train_min = y_train.min()
        self.train_max = y_train.max()

    # ------------------------------------------------------------------ 工具
    def build_seq(self, X, y, seq_len, out_steps=1):
        xs, ys = [], []
        for i in range(seq_len, len(X) - out_steps + 1):
            xs.append(X[i - seq_len:i, :])
            ys.append(y[i:i + out_steps])
        return np.array(xs), np.array(ys)

    def _forward(self, windows):
        Xt = torch.from_numpy(np.ascontiguousarray(windows)).float()
        self.net.eval()
        with torch.no_grad():
            return self.net(Xt).numpy()

    def predict(self, X_test):
        """单步（out_steps=1）预测：为测试段每一行输出一步预测。"""
        seq_len = self.seq_len
        X = np.concatenate([self.X_train_end, X_test], axis=0)
        wins = [X[i - seq_len:i, :] for i in range(seq_len, len(X))]
        if not wins:
            return np.array([])
        pred = self._forward(wins)
        return pred.flatten() if pred.shape[1] == 1 else pred

    def predict_blocks(self, X, origins, out_steps=None):
        """多步预测：对每个起点 origin（窗口右端，不含）输出 out_steps 步。

        返回 shape=(len(origins), out_steps) 的二维数组。
        """
        seq_len = self.seq_len
        H = int(out_steps or self.out_steps)
        wins = []
        for o in origins:
            if o - seq_len < 0:
                raise ValueError(f"起点 {o} 之前不足 {seq_len} 个时间步，无法构造输入窗口")
            wins.append(X[o - seq_len:o, :])
        if not wins:
            return np.empty((0, H))
        pred = self._forward(wins)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        return pd_reshape(pred, H)


def pd_reshape(pred, H):
    """把网络输出规整为 (n, H)，兼容输出维与 H 不一致的情况。"""
    pred = np.asarray(pred)
    if pred.ndim == 1:
        return pred.reshape(-1, 1)
    if pred.shape[1] == H:
        return pred
    if pred.shape[1] > H:
        return pred[:, :H]
    pad = np.repeat(pred[:, -1:], H - pred.shape[1], axis=1)
    return np.concatenate([pred, pad], axis=1)
