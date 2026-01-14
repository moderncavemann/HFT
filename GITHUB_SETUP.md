# GitHub 设置指南

本地仓库已经初始化并创建了第一个commit。现在需要在GitHub上创建远程仓库并推送。

## 📋 步骤

### 1. 在GitHub上创建新仓库

访问 https://github.com/new 并创建一个新仓库:

**推荐设置**:
- **Repository name**: `GenLOB-Diff` 或 `HFT-WorldModel`
- **Description**: `Diffusion-Based World Model for High-Frequency Trading LOB Generation`
- **Visibility**:
  - ✅ Public (如果希望开源)
  - ⬜ Private (如果希望保密)
- **Initialize**:
  - ⬜ 不要勾选 "Add a README file"
  - ⬜ 不要勾选 "Add .gitignore"
  - ⬜ 不要勾选 "Choose a license"

  (因为我们已经在本地创建了这些文件)

### 2. 连接远程仓库

创建完成后,GitHub会显示命令。运行以下命令:

```bash
# 进入项目目录
cd "/Users/guanghaowu/Library/Mobile Documents/com~apple~CloudDocs/HFT/HFT"

# 添加远程仓库 (替换YOUR_USERNAME为你的GitHub用户名)
git remote add origin https://github.com/YOUR_USERNAME/GenLOB-Diff.git

# 或使用SSH (如果已配置SSH密钥)
# git remote add origin git@github.com:YOUR_USERNAME/GenLOB-Diff.git

# 推送到GitHub
git push -u origin main
```

### 3. 验证

访问你的GitHub仓库页面,确认所有文件已经上传。

---

## 📁 已提交的文件

✅ **核心代码** (11个)
- `models/genlob_diff.py` - 模型架构
- `train_genlob.py` - 主训练脚本
- `sample_genlob.py` - 采样生成
- `evaluate_model.py` - 性能评估
- `test_multi_step.py` - 多步测试
- `action_dataset.py` - 动作提取
- `train_with_actions.py` - 动作训练
- `train_physics_focused.py` - 物理微调
- `etl_pipeline.py` - 数据ETL
- `validate_data.py` - 数据验证
- `visualize_lob.py` - 可视化

✅ **工具脚本** (3个)
- `monitor_training.sh` - 训练监控
- `run_all_tasks.sh` - 自动化流程
- `setup.sh` / `setup_hft_lab.sh` - 环境设置

✅ **数据处理** (4个)
- `get_data.py` - 数据下载
- `download_more_data.py` - 扩展数据
- `process_*.py` - 各种数据源处理

✅ **文档** (5个)
- `README.md` - 项目主文档
- `PROGRESS_REPORT.md` - 详细进度报告
- `LICENSE` - MIT许可证
- `CITATION.bib` - 学术引用
- `.gitignore` - Git忽略规则

✅ **配置**
- `requirements.txt` - Python依赖
- `environment.yml` - Conda环境

✅ **可视化**
- `action_distributions.png` - 动作分布
- `generation_demo.png` - 生成示例

---

## 🚫 未提交的文件 (已在.gitignore中)

这些文件太大或可以重新生成,不适合提交到git:

- ❌ `checkpoints_*/` - 模型检查点 (~2GB)
- ❌ `data/processed/` - 处理后的数据 (~几百MB)
- ❌ `evaluation_results*/` - 评估结果 (可重新生成)
- ❌ `*.log` - 日志文件
- ❌ `__pycache__/` - Python缓存

---

## 💾 如何分享大文件 (可选)

如果需要分享模型检查点或数据:

### 选项1: Git LFS (推荐)
```bash
# 安装Git LFS
brew install git-lfs  # macOS
# 或 apt-get install git-lfs  # Linux

# 初始化
git lfs install

# 追踪大文件
git lfs track "*.pt"
git lfs track "*.npz"

# 提交
git add .gitattributes
git commit -m "Add Git LFS tracking"
git push
```

### 选项2: 云存储链接
在README中添加链接:
- Google Drive
- Dropbox
- Hugging Face Hub
- Zenodo (学术用)

### 选项3: Release资产
在GitHub Releases中上传:
```bash
# 创建release
gh release create v1.0.0 \
    checkpoints_physics_tuned/checkpoint_epoch125.pt \
    --title "GenLOB-Diff v1.0.0" \
    --notes "Best model checkpoint"
```

---

## 📝 后续操作

### 推送后建议:

1. **添加Topics** (在GitHub仓库页面)
   - `deep-learning`
   - `diffusion-models`
   - `high-frequency-trading`
   - `limit-order-book`
   - `pytorch`
   - `world-models`
   - `financial-ml`

2. **创建GitHub Actions** (可选)
   - 自动运行测试
   - 代码质量检查
   - 文档生成

3. **添加Badges** (在README顶部)
   ```markdown
   ![Python](https://img.shields.io/badge/python-3.9+-blue)
   ![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red)
   ![License](https://img.shields.io/badge/license-MIT-green)
   ```

4. **启用Issues和Discussions**
   - 方便协作和反馈

---

## 🔧 常用Git命令

```bash
# 查看状态
git status

# 查看提交历史
git log --oneline

# 添加新文件
git add <file>
git commit -m "描述"
git push

# 查看远程仓库
git remote -v

# 拉取更新
git pull

# 创建分支
git checkout -b feature/new-feature

# 合并分支
git checkout main
git merge feature/new-feature
```

---

## ✅ 完成检查清单

- [ ] 在GitHub上创建仓库
- [ ] 添加远程仓库地址
- [ ] 推送代码 (`git push -u origin main`)
- [ ] 验证文件已上传
- [ ] 添加仓库描述和Topics
- [ ] (可选) 设置Git LFS用于大文件
- [ ] (可选) 上传模型到Release
- [ ] (可选) 添加Badges到README

---

## 📞 需要帮助?

如果遇到问题:
1. 检查GitHub用户名和仓库名是否正确
2. 确认网络连接
3. 验证Git凭据 (`git config --list`)
4. 查看错误信息并搜索解决方案

**当前Git配置**:
```bash
git config user.name
git config user.email
```

如果未设置,运行:
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

---

**本地仓库已就绪,等待推送到GitHub!** 🚀
