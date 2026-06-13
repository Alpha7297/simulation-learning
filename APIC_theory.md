# APIC项目理论基础

## 1.核心思想

PIC只在粒子上保存平移速度$v_p$，P2G时每个粒子把同一个速度加权传给周围网格。这样做稳定但耗散较强。

FLIP保存速度增量，G2P时把网格速度变化量加回粒子速度。这样耗散较小，但容易保留噪声。

APIC(Affine Particle-In-Cell)在每个粒子上额外保存一个局部仿射速度矩阵$C_p$，用一阶速度场近似粒子附近的速度分布：

$$
v(x)\approx v_p+C_p(x-x_p)
$$

其中$x_p$是粒子位置，$v_p$是粒子平移速度，$C_p$描述粒子邻域内速度对空间的一阶变化。二维流体中$C_p$是$2\times2$矩阵。

APIC的关键不是在网格上独立保存$\nabla v$，而是在粒子上保存$C_p$。网格仍然主要作为中间速度场，用于压力投影、粘性更新和边界处理。

## 2.核函数

仍然使用二次B-spline核函数：

$$
B_{2r}=\begin{cases}
\frac{3}{4}-r^2&|r|<1/2\\
\frac{1}{2}(\frac{3}{2}-|r|)^2&1/2\leq|r|\leq3/2\\
0&|r|\geq3/2
\end{cases}
$$

二维权重为：

$$
w_{ip}=B_2(\frac{x_i-x_p}{h})B_2(\frac{y_i-y_p}{h})
$$

其中$i$表示网格节点，$p$表示粒子，$h$是网格边长。

## 3.粒子状态

APIC粒子需要保存：

$$
x_p,v_p,m_p,C_p
$$

其中$m_p$是粒子质量。当前实验中粒子质量固定，密度由P2G得到的网格密度估计：

$$
\rho_i=\frac{1}{h^2}\sum_p m_p w_{ip}
$$

如果使用IDP修正，压力方程仍然使用局部网格密度$\rho_i$和平均密度$\rho_{avg}$，APIC只改变粒子和网格之间传递速度/动量的方式。

## 4.P2G

PIC的P2G速度传递为：

$$
v_i=\frac{\sum_p w_{ip}v_p}{\sum_p w_{ip}}
$$

APIC中，粒子传给网格的不是单一速度$v_p$，而是粒子仿射速度场在网格点$x_i$处的值：

$$
v_{p\to i}=v_p+C_p(x_i-x_p)
$$

因此网格动量为：

$$
m_i v_i=\sum_p w_{ip}m_p(v_p+C_p(x_i-x_p))
$$

网格质量为：

$$
m_i=\sum_p w_{ip}m_p
$$

所以：

$$
v_i=\frac{\sum_p w_{ip}m_p(v_p+C_p(x_i-x_p))}{\sum_p w_{ip}m_p}
$$

当前交错网格中，$v_x$和$v_y$分别存储在不同位置，因此实际实现时需要分别对$x$方向速度节点和$y$方向速度节点计算$x_i-x_p$和权重。

## 5.网格更新

P2G后，网格阶段和PIC/FLIP一致。先在网格上进行粘性更新：

$$
v^*=v^n+\Delta t\nu\nabla^2 v^n
$$

其中：

$$
\nu=\frac{\mu}{\rho}
$$

然后求解压力泊松方程：

$$
\nabla^2p=-\beta\frac{\rho-\rho_{avg}}{\Delta t^2}+\frac{\rho_{avg}}{\Delta t}\nabla\cdot v^*
$$

最后用压力梯度修正速度：

$$
v^{n+1}=v^*-\frac{\Delta t}{\rho_{avg}}\nabla p
$$

APIC不要求在网格上独立更新$C$或$\nabla v$。更新后的格点速度$v_i^{n+1}$已经包含了外力、粘性和压力投影的结果。

## 6.G2P

G2P时需要从更新后的网格速度重建两个粒子量：

$$
v_p^{n+1}=\sum_i w_{ip}v_i^{n+1}
$$

以及新的仿射矩阵：

$$
C_p^{n+1}=\frac{4}{h^2}\sum_i w_{ip}v_i^{n+1}(x_i-x_p)^T
$$

这个公式对应二次B-spline核函数。它可以理解为从网格速度场中恢复粒子附近的一阶速度结构。

如果使用交错网格，需要分别从$x$速度节点和$y$速度节点采样，并分别组装$C_p$的两行：

$$
C_{p,0:}=\frac{4}{h^2}\sum_i w^x_{ip}v^x_i(x^x_i-x_p)^T
$$

$$
C_{p,1:}=\frac{4}{h^2}\sum_i w^y_{ip}v^y_i(x^y_i-x_p)^T
$$

其中$x^x_i$是$x$方向速度所在的网格位置，$x^y_i$是$y$方向速度所在的网格位置。

## 7.和PIC/FLIP的区别

PIC的G2P是直接插值速度：

$$
v_p^{n+1}=\sum_i w_{ip}v_i^{n+1}
$$

FLIP的G2P是插值速度增量：

$$
v_p^{n+1}=v_p^n+\sum_i w_{ip}(v_i^{n+1}-v_i^n)
$$

APIC的G2P是插值速度并重建一阶局部速度场：

$$
v_p^{n+1}=\sum_i w_{ip}v_i^{n+1}
$$

$$
C_p^{n+1}=\frac{4}{h^2}\sum_i w_{ip}v_i^{n+1}(x_i-x_p)^T
$$

因此APIC比PIC多保存局部旋转和剪切信息，比FLIP更稳定，通常能减少PIC的数值耗散，同时避免纯FLIP的部分噪声。

## 8.与Taylor-Green验证的关系

当前Taylor-Green实验中，解析速度为：

$$
\phi(x,y)=(\sin(2\pi x)\cos(2\pi y),-\cos(2\pi x)\sin(2\pi y))
$$

粘性衰减后的解析速度为：

$$
v_{exact}=u_0e^{-8\pi^2\nu t}\phi(x,y)
$$

其中当前代码使用单位周期区域$[0,1]^2$，所以衰减率包含$8\pi^2$。

速度误差为：

$$
vel\_L2=\sqrt{\frac{\sum_p|v_p-v_{exact,p}|^2}{\sum_p|v_{exact,p}|^2}}
$$

主模态振幅为：

$$
amp=\frac{\sum_p v_p\cdot\phi_p}{\sum_p\phi_p\cdot\phi_p}
$$

残差为：

$$
residual=\sqrt{\frac{\sum_p|v_p-amp\phi_p|^2}{\sum_p|amp\phi_p|^2}}
$$

其中$amp$衡量理论Taylor-Green主模态还剩多少，$residual$衡量速度场已经偏离主模态多少。

密度平均为：

$$
\rho_{avg}=\frac{1}{N}\sum_i\rho_i
$$

它主要检查总质量是否守恒。局部密度误差为：

$$
rho\_L2=\sqrt{\frac{\sum_i(\rho_i-\rho_0)^2}{N\rho_0^2}}
$$

它衡量粒子是否出现局部凝聚或稀疏。对于APIC/PIC/FLIP对比，建议同时观察$vel\_L2$、$amp$、$residual$和$rho\_L2$，否则单独的速度L2无法区分耗散、相位污染和密度分布劣化。

## 9.实现要点

在当前代码结构中，APIC至少需要新增粒子场：

$$
C_p\in\mathbb{R}^{2\times2}
$$

P2G时，把原本的粒子速度贡献：

$$
v_p
$$

替换成：

$$
v_p+C_p(x_i-x_p)
$$

G2P时，除了更新$v_p$，还需要用更新后的网格速度重建$C_p$。

如果继续保留PIC/FLIP/APIC统一实验接口，可以把APIC看作第三种G2P/P2G传输策略，而压力求解、粘性更新、周期边界和误差统计都可以保持一致。