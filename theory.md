# 理论基础

## 核函数

用B-spline核函数

$$
B_{2r}=\begin{cases}
\frac{3}{4}-r^2&|r|<1/2\\
\frac{1}{2}(\frac{3}{2}-|r|)^2&1/2\leq|r|\leq 3/2\\
0&|r|\geq 3/2
\end{cases}
$$

其中$r=\frac{x1-x2}{h}$，$h$是网格边长

## 理论建模

当前实验中总粒子数为4倍liquid网格数

所有网格均为liquid网格，不设置air或solid格子

边界条件与README中的Taylor-Green vortex实验一致，左右边界和上下边界均为周期边界

$$
u(x,0,t)=u(x,2\pi,t)\\
u(0,y,t)=u(2\pi,y,t)\\
p(x,0,t)=p(x,2\pi,t)\\
p(0,y,t)=p(2\pi,y,t)
$$

网格为交错网格，右侧边储存该网格x方向速度，下侧边储存该网格y方向速度

而网格中心储存压强信息

## 仿真迭代

1.进行P2G，将粒子速度投影到网格

2.加入外力，迭代更新压强，用更新后的压强修正速度

3.进行G2P，将网格速度投影到粒子

4.用速度更新位移

## 详细公式

### 1.P2G

首先用粒子坐标更新粒子所在的网格编号

之后更新网格类型，记录网格当前速度，之后清空速度和密度

下一步对所有粒子，将自己的权重加入周围9个格子

将密度权重加入grid_rho

最后对于所有liquid格子，计算加权平均后的速度

$$
\vec{v_i}=\frac{\sum_j w_{ij} v_j}{\sum_j w_{ij}}
$$

对于APIC，速度$v_j'=v_j+C_p(x-x_j)$

### 2.Solve pressure

核心两个方程

$$
\rho \frac{\partial v}{\partial t}=-\nabla p+\eta \nabla^2 v+f_{ext}\\
\frac{\partial \rho}{\partial t}+\rho \nabla\cdot v=0
$$

第一步，忽略压强获取新速度

$$
v_{new}=v+\frac{dt}{\rho}(f_{ext}+\eta \nabla^2 v)
$$

第二步，加入压强，求解压力泊松方程

这里有两种方法，第一种是修正速度的IDP方法

$$
\nabla^2 p=-\beta \frac{\rho-\rho_{avg}}{dt^2}+\frac{\rho_{avg}}{dt}\nabla\cdot v
$$

第二种是修正位置的IDP方法。此时压力泊松方程只负责速度的不可压投影，不再把密度误差加入速度修正：

$$
\nabla^2 p=\frac{\rho_{avg}}{dt}\nabla\cdot v
$$

速度仍然按压力梯度修正：

$$
v_{next}=v_{new}-\frac{dt}{\rho_{avg}}\nabla p
$$

之后先用速度推进粒子位置：

$$
x_p^*=x_p+dtv_p
$$

根据推进后粒子重新P2G得到新的网格密度$\rho_i$。为了修正局部密度误差，额外求解一个只用于位置修正的标量场$\phi$：

$$
\nabla^2\phi=\rho-\rho_{avg}
$$

然后用$\phi$的梯度移动粒子：

$$
\Delta x_p=\frac{\beta}{\rho_{avg}}\nabla\phi(x_p^*)
$$

$$
x_p^{n+1}=x_p^*+\Delta x_p
$$

位置修正的Poisson方程仍使用周期边界。求得网格中心的$\phi_i$后，求出所有网格中心位置的$\nabla \phi$，之后用粒子周围九个格子平均$\nabla \phi$

由于当前实验中所有格子都是liquid格子，且上下左右均为周期边界，因此压力泊松方程不再使用air或solid边界条件。离散拉普拉斯算子在边界处直接取周期邻居，例如左边界的左邻居为最右侧格子，右边界的右邻居为最左侧格子；上下边界同理。

$$
p_{i,-1}=p_{i,N_y-1},\quad p_{i,N_y}=p_{i,0}\\
p_{-1,j}=p_{N_x-1,j},\quad p_{N_x,j}=p_{0,j}
$$

周期压力泊松方程的压强只确定到一个常数，因此迭代过程中需要固定一个参考压强

之后使用Gauss-seidel迭代求解
第三步，用新的压强更新速度

$$
v_{next}=v_{new}-\frac{dt}{\rho}\nabla p
$$

### 3.G2P

这一步需要做的是将网格速度投影回粒子

#### PIC

对于每个粒子，取周围九个网格更新该粒子的速度

$$
v_i=\frac{\sum_j w_{ij}v_j}{\sum_j w_{ij}}
$$

即得到PIC速度

#### FLIP

对于每个粒子，取周围9个网格更新该粒子的速度

$$
v_i=\frac{\sum_j w_{ij}(v_j^{curr}-v_j^{old})}{\sum_j w_{ij}}+v_i^{old}
$$

即得到FLIP速度

之后使用系数$\alpha$混合

$$
v_{new}=(1-\alpha)v_{PIC}+\alpha v_{FLIP}
$$

#### APIC

更新公式是:

$$
C_j=\frac{4}{h^2}\sum_i w_{ij} v_i^{n+1} (x_i-x_j)^T
$$

### 4.Update pos

用粒子的速度更新粒子的位移
之后渲染
