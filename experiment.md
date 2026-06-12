## 实验设计

对于这个项目，我有几个点想要探究，因此设计如下几个实验

### 1.离散误差

即核函数积分
$$
f(r)=\int W(r-r')f(r')d r'
$$
和求和
$$
f(r)\sim \sum_{neighbour} W(r-r_i)f(r_i)
$$
之间的误差，设计和数据见
experiment/experiment1/result.md

### 2.PIC误差

即PIC中P2G G2P的转换会造成多少误差
设计和数据见
experiment/experiment2/result.md

### 3.FLIP误差

即G2P这一步会造成多少误差
设计和数据见
experiment/experiment3/result.md

### 4.密度的误差

即IDP和SPH在密度误差上的对比
设计和数据见
experiment/experiment4/result.md

### 5.泊松方程求解实验

即泊松方程是否正确应用了边界条件
设计和数据见
experiment/experiment5/result.md