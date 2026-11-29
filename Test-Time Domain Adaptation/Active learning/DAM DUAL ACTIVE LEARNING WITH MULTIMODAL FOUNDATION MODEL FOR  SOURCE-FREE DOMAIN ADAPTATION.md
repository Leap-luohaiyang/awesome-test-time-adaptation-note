#### Dual-Focused Active Supervision
$$
\begin{aligned}
\mathcal{L}_C
&=
\mathcal{L}_{ce}+\mathcal{L}_{kg} \\
&=
\mathbb{E}_{x\in\mathcal{T}_q}
\mathrm{CE}\left(\mathbf{e}_y\,\|\,p_V(x)\right)
+
\frac{1}{C}
\sum_{k=1}^{C}
\left\|\mathbf{w}_k-\mathbf{w}_k^0\right\|_2^2,
\end{aligned}
$$
follow supervised prompt learning strategy 策略，以上损失用于优化 VLM 当中可学习的类别提示（category prompts / context vectors），从而更新文本的 embedding。整个 VLM 是冻结的
#### Alternating Distil
将本身要训练的模型和 VLM 分别作为教师 A 和学生 B 进行迭代蒸馏
定义：
- 教师的输出分布 
$$\tilde{p}_{A\leftarrow B}
=
\begin{cases}
e_y, & x\in\mathcal{T}_q\text{ with label }y,\\[4pt]
\mathrm{F}\left(B(x)/\tau_B\right), & x\in\mathcal{T}\setminus\mathcal{T}_q,
\end{cases}$$
$e_y$：one-hot vector of the ground-truth label；$F(\cdot)$：Softmax 函数 
- 采样权重 $\mathcal{W}$
$$
\mathcal{W}
=
\begin{cases}
\beta_q, & x\in\mathcal{T}_q\text{ with label }y,\\[4pt]
\beta, & x\in\mathcal{T}\setminus\mathcal{T}_q,
\end{cases}
\tag{3}
$$
学生的预测：$$
p_A^{\tau_A}(x)=\mathrm{F}(A(x)/\tau_A)
$$
温度 $\tau_A$、$\tau_B$ 控制软硬程度：越小，Softmax 越尖锐。$\to 0$ 时退化为 one-hot 硬伪标签

##### 方向一：本身要训练的模型 $\to$ VLM 的蒸馏
让 VLM 吸收本身要训练的模型在目标域上学到的任务特定判别知识，使原本 source-agnostic 的 VLM 监督逐渐任务特化
从模型的预测中，对每个类别选取置信度最高的 top-N 个样本构成 $X_{top}$
对于查询集 $\mathcal{T}_q$ 中的样本，教师输出是真实标签；对于 $X_{top}$ 中的样本，教师输出是软预测
##### 方向二：VLM 的蒸馏 $\to$ 本身要训练的模型
用 VLM 的跨模态泛化知识监督模型在整个目标域上的适应，弥补稀疏人工标注的不足
对于查询集 $\mathcal{T}_q$ 中的样本，教师输出是真实标签；对于 $\mathcal{T}\setminus\mathcal{T}_q$ 中的样本，教师输出是硬伪标签
##### 方向一为什么用软标签
目标模型在目标域上逐渐获得类间判别结构，其软预测包含类别之间的相对关系。用软标签教 VLM，可以让 VLM 的 prompt 不只记住硬类别，还能吸收目标模型的类间结构信息
##### 方向二为什么硬标签
VLM 的预测来自多模态余弦相似度。对未标注目标样本，将 VLM 产生的硬标签作为伪标签来监督目标模型可以减少 VLM 软概率中可能不可靠的不确定性，把 VLM 的类别判断直接传给学生模型
