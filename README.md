# GenLOB-Diff: 高频交易世界模型

基于扩散模型的限价订单簿(LOB)生成世界模型,用于高频交易策略开发和市场模拟。

## 🎯 项目概述

GenLOB-Diff是一个action-conditioned diffusion world model,能够:
- 📈 生成realistic的未来LOB状态
- 🎮 基于交易动作进行条件生成
- ⚖️ 遵守物理约束(无交叉订单簿)
- 🚀 优化用于Apple Silicon (M3 Ultra MPS)

## 📊 模型架构

- **主干网络**: 1D ResNet with FiLM conditioning
- **参数量**: 5.4M
- **输入**:
  - History: 90个时间步的LOB状态 (40维特征)
  - Action: 5维交易动作向量
- **输出**: 10个时间步的未来LOB状态

## 🚀 快速开始

### 训练模型
```bash
# 从头训练
python train_genlob.py --epochs 100 --batch-size 256

# 从检查点恢复
python train_genlob.py --resume ./checkpoints_v5/checkpoint_latest.pt
```

### 生成样本
```bash
# Demo生成和可视化
python sample_genlob.py --checkpoint ./checkpoints_v5/checkpoint_latest.pt --demo

# DDIM采样 (更快)
python sample_genlob.py --checkpoint ./checkpoints_v5/checkpoint_latest.pt
```

### 评估模型
```bash
# 完整评估
python evaluate_model.py --checkpoint ./checkpoints_v5/checkpoint_latest.pt

# 多步轨迹测试
python test_multi_step.py --checkpoint ./checkpoints_v5/checkpoint_latest.pt --n-steps 10
```

## 📁 项目结构

```
HFT/
├── models/
│   └── genlob_diff.py          # 模型架构
├── data/
│   └── processed/              # 处理后的数据
├── checkpoints_v5/             # 训练检查点
├── train_genlob.py             # 主训练脚本
├── sample_genlob.py            # 采样和生成
├── evaluate_model.py           # 性能评估
├── test_multi_step.py          # 多步预测测试
├── action_dataset.py           # 动作提取
├── train_with_actions.py       # 动作条件训练
├── train_physics_focused.py    # 物理约束微调
├── monitor_training.sh         # 训练监控
└── run_all_tasks.sh           # 自动化流程
```

## 📈 当前进度

### 训练状态
- ✅ Epoch 1-50: 初始训练完成
- 🟡 Epoch 51-100: 继续训练中 (当前77/100)
- 训练损失: 0.996 → 0.132 (87%改善)
- 验证损失: 1.011 → 0.153 (85%改善)

### 性能指标 (Epoch 75 初步评估)
```
重建质量:
  MAE: 0.904
  RMSE: 1.180
  Price MAE: 0.740

⚠️ 需要改进:
  Crossed Book Rate: 50.9% (目标: <5%)
  Temporal Correlation: -0.002 (目标: >0.5)
```

## 🔧 优化选项

### 物理约束微调
增强物理约束以减少违规:
```bash
python train_physics_focused.py \
    --pretrained ./checkpoints_v5/checkpoint_latest.pt \
    --physics-loss-weight 1.0 \
    --epochs 30
```

### 动作条件微调
使用真实交易动作:
```bash
# 1. 提取动作
python action_dataset.py

# 2. 微调模型
python train_with_actions.py \
    --pretrained ./checkpoints_v5/checkpoint_latest.pt \
    --epochs 50
```

## 📊 评估流程

### 自动化评估
```bash
# 运行完整评估流程
./run_all_tasks.sh
```

包含:
1. 性能评估 (MSE, MAE, 相关性)
2. 物理约束分析
3. 多步轨迹生成
4. 动作提取和可视化

## 🎯 性能目标

| 指标 | 当前 | 最低要求 | 理想目标 |
|-----|------|---------|---------|
| MSE | 1.39 | < 1.0 | < 0.5 |
| MAE | 0.90 | < 0.5 | < 0.3 |
| Crossed Book Rate | 50.9% | < 5% | < 1% |
| Temporal Correlation | -0.002 | > 0.5 | > 0.7 |

## 🛠️ 技术栈

- **深度学习**: PyTorch 2.0+
- **加速**: Apple MPS (Metal Performance Shaders)
- **数据**: BTCUSDT 10-level LOB data
- **扩散**: DDPM/DDIM采样
- **条件**: FiLM (Feature-wise Linear Modulation)

## 📝 核心特性

### 1. 物理约束
- ✅ 防止crossed book (bid < ask)
- ✅ 单调价格阶梯
- ✅ Spread永远为正
- 方法: 训练时物理损失 + 采样时后处理

### 2. Action条件生成
- 5维动作空间:
  - Direction: buy/hold/sell
  - Size: 订单量
  - Aggressiveness: spread跨越
  - Duration: 持有期
  - Urgency: 执行紧迫性

### 3. 多步生成
- 自回归滑动窗口
- 可配置步数
- 误差累积分析

## 🐛 已知问题

1. **物理违规率高** (~50%)
   - 解决方案: 增加物理损失权重或后处理
   - 状态: 微调脚本已准备

2. **时间相关性低**
   - 可能原因: 训练未完成或模型容量
   - 状态: 等待完整训练

3. **负spread**
   - 不合理的LOB状态
   - 解决方案: 强制约束

## 📚 参考文献

相关工作:
- DDPM (Ho et al., 2020)
- DDIM (Song et al., 2020)
- FiLM (Perez et al., 2017)
- WaveNet (van den Oord et al., 2016)

## 🤝 贡献

欢迎贡献!主要待办事项:
- [ ] 完成100 epoch训练
- [ ] 优化物理约束
- [ ] 超参数调优
- [ ] 更多评估指标
- [ ] 文档完善

## 📄 许可证

研究项目,目标发表于KDD 2026。

## 📞 联系方式

有问题?查看 `PROGRESS_REPORT.md` 获取详细进度和诊断。

---

**最后更新**: 2026-01-14
**状态**: 训练中 (77/100 epochs)
**下一步**: 完成训练 → 完整评估 → 物理优化
