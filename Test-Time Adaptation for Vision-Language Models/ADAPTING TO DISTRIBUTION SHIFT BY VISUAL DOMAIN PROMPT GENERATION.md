### 背景
- 在 DG 和 TTA 当中利用视觉提示调整（Visual Prompt Tuning，VPT）的现有方法**没有**采用具有更强大的域外泛化能力的大型基础模型（large foundation models， FMs）作为视觉主干
- 在 Few-shot TTA 当中，仅使用少量目标样本对 FM 进行微调会导致严重过拟合并损害其泛化能力
- 将源域知识的建模过程和学习适应的过程这二者划分开来作为独立的训练阶段能会损害知识向未知领域的转移
### 本文所提方法
提出了一个提示生成器，为每个目标域生成特定于域的视觉提示（domain-specific visual prompt for each target domain）
核心思想：从一些未标记数据中提取纯化的特定领域知识的方法，以指导领域转移下的 CLIP 视觉特征
#### 总体流程
源域知识库 → 条件域提示生成器 → 域引导模块 → 分类/回归预测
#### 可迁移知识库
$$\mathbf{B}\in\mathbb{R}^{Z\times d}=\{\mathbf{b}_1,\dots,\mathbf{b}_Z\}$$
其中 $d$ 与 CLIP 图像嵌入维度一致，$Z$ 控制知识库大小
为了让知识库条目保持各自 specialty、减少冗余，论文加入相关性损失，通过降低条目间内积来鼓励正交性：
$$\mathcal{L}_{corr}(\mathbf{B})
=
\left\|
\mathbf{B}\mathbf{B}^{T}
-
\mathrm{diag}(\mathbf{B}\mathbf{B}^{T})
\right\|_2$$
#### 条件域提示生成器
给定目标域的一小批无标签图像 $\mathbf{x}$，先用 CLIP 图像编码器得到嵌入 $\mathbf{E}(\mathbf{x})$。
提示生成器 $G$ 以 $\mathbf{E}(\mathbf{x})$ 为条件、以知识库 $\mathbf{B}$ 为查询，通过交叉注意力将源域可迁移知识压缩为域特定提示：
$$
\mathbf{P}
=
\mathrm{AvePool}
\left(
G(\mathbf{E}(\mathbf{x}),\mathbf{B})
\right)
$$
其中注意力计算为：
$$
Q=\mathbf{B}W_Q,\quad
K=\mathbf{E}(\mathbf{x})W_K,\quad
V=\mathbf{E}(\mathbf{x})W_V
$$
$$
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^T}{\sqrt{h}}
\right)V
$$
生成结果为域提示：
$$
\mathbf{P}\in\mathbb{R}^{Z\times d}
$$
该提示对一个目标域只生成一次，随后复用于该域所有数据
#### 域感知对比损失
为了让生成的域提示 **类别无关**、具有“同域相似、异域相异”的性质，论文构造包含多个域图像的对比批次 $\mathbf{X}$，并采用 soft-nearest neighbor 对比损失：
$$
\mathcal{L}_{dac}(\mathbf{X})
=
-
\frac{1}{|\mathbf{X}|}
\sum_i
\log
\frac{
\sum_{j:\,d(x_i)=d(x_j),\,j\ne i}
\exp
\left(
-\|\mathbf{P}^i-\mathbf{P}^j\|_2/\tau
\right)
}{
\sum_{k\ne i}
\exp
\left(
-\|\mathbf{P}^i-\mathbf{P}^k\|_2/\tau
\right)
}
$$
其中：
- $d(x_i)$ 表示图像所属域 ID；
- $\tau=0.1$。
该损失拉近同域提示、推远异域提示，从而纯化域特定知识
#### 域引导模块
生成域提示 $\mathbf{P}$ 后，论文设计域引导模块 $GM$ 将域特定知识与 CLIP 通用语义特征混合。
具体做法是给 $\mathbf{P}$ 追加一个可学习 `[CLS]` token，并与 $\mathbf{E}(\mathbf{x})$ 一起输入由双向交叉注意力层堆叠而成的 $GM$：
$$
[\texttt{CLS}]'
=
GM
\left(
[\mathbf{P},[\texttt{CLS}]],
\mathbf{E}(\mathbf{x})
\right)
$$
$$
y'
=
\mathrm{MLP}
\left(
[\texttt{CLS}]'
\right)
$$
最终预测 $y'$ 与真实标签 $y$ 计算任务损失 $\mathcal{L}_{task}$：
- 分类任务用交叉熵；
- 回归任务用 MSE。
---
#### 总损失
所有模块联合训练，总损失为：
$$
\mathcal{L}_{all}
=
\mathcal{L}_{task}
+
\lambda\mathcal{L}_{corr}
+
\gamma\mathcal{L}_{dac}
$$
### 训练策略
#### 域情景训练
论文采用 episodic learning 模拟少样本域适应过程。每个 episode 中：
1. 采样一个源域 $\mathcal{D}_s^n$；
2. 从该域采样互不重叠的 support set $\mathbf{x}_S$ 和 query set $(\mathbf{x}_Q,\mathbf{y}_Q)$；
3. 额外采样 $C$ 个其他源域的数据，与 support set 组成对比批次 $\mathbf{X}$；
4. 用 support set 生成域提示：$$
   \mathbf{P}=G(\mathbf{E}(\mathbf{x}_S),\mathbf{B})$$
5. 在 query set 上评估引导后的预测：
   $$
   \mathbf{y}_Q'
   =
   \mathrm{MLP}
   \left(
   GM([\mathbf{P},[\texttt{CLS}]],\mathbf{E}(\mathbf{x}_Q))
   \right)
   $$
6. 用 $\mathcal{L}_{all}$ 联合更新提示生成器 $G$、知识库 $\mathbf{B}$ 和引导模块 $GM$。
这种设计让“源域知识建模”和“学习如何适应”在同一个元学习框架中同时进行。
#### 利用无标签域 ID 数据
论文指出类别标签昂贵，但域 ID 容易获得。WILDS 提供大规模仅有域 ID 的无标签数据。
VDPG 可先用 $\mathcal{L}_{corr}$ 和 $\mathcal{L}_{dac}$ 在此类数据上预训练知识库和提示生成器，再执行域情景训练，以增强域知识生成能力
### 推理过程
推理仅涉及前向传播，不需要梯度更新：
1. 对每个目标域，取少量无标签图像；
2. 用 CLIP 图像编码器提取特征；
3. 通过提示生成器生成该域的域提示 $\mathbf{P}$；
4. 将该提示输入域引导模块，处理该目标域的所有图像并输出预测。
由于 CLIP 图像编码器保持冻结，VDPG 不访问基础模型权重，可在黑盒 API 设定下使用，并显著降低内存开销和隐私泄露风险，适合资源受限设备部署
